"""Coverage of the credible intervals of the Bayesian fits of the
regressions with covariates on every parameter (``Distributional``,
``ZeroInflated``, ``PromotionTimeCure``), the Royston-Parmar models and
the parametric frailty regressions (the Laplace engine).

Two studies of each family, as for the proportional hazards and additive
hazards fits in ``test_coverage_laplace_regression.py``. The rules,
seeds, sizes and replicate counts below were fixed and committed before
any replicate at these seeds was run (7 Dec 2026); only the time of two
replicates of each scenario at other seeds (``SEED_SHIFT`` 990000) was
read first, to see that every scenario runs.

**1. Truths drawn from the priors** (``PRIOR_SCENARIOS``). If the
parameters are drawn from the priors and the data from them, an exact
posterior's 90% interval holds the truth in 90% of replicates; this
measures what the normal approximation (and, for the frailty fit, its
reweighting) costs.

- 300 replicates per scenario; replicate ``r`` of scenario ``s`` (its
  place in ``PRIOR_SCENARIOS``) draws the true parameters from the
  priors and simulates its data with seed ``48100 + 1000 s + r``.
- Each parameter's 90% two-sided interval (5% to 95% points) holds the
  truth in 0.90 +- 0.05 of the fits made (three standard errors at
  300).
- These fits can refuse by design (a Laplace approximation that cannot
  be trusted). Refusals are counted and printed; more than a tenth of
  the replicates refused fails the scenario, and the coverage is over
  the fits made.
- The design of each scenario is fixed for every replicate: the same
  covariates and censoring time, from the priors' central model.
- One cell fails its rule and is kept as a strict expected failure
  (``_FOUND``; the maintainer's decision of 9 Dec 2026 in
  ``DECISIONS.md``): ``WeibullDistributional``'s ``alpha``, 0.843 of 300.
  Only that cell's coverage is excused; anything else fails as before,
  and so does the cell passing. Likewise in the second study
  (``_FOUND_EDGE``): ``WeibullZeroInflated``'s two cells of the
  probability of a failure at time 0, 0.789 and 0.954, and
  ``RoystonParmar``'s ``sf(4)``, 0.829.

The Royston-Parmar models have no scenario here: their knots are placed
on each data set, so a spline's coefficients cannot be drawn from a
prior before the data exist. Their coverage is the second study's.

**2. One truth near each family's edge, with the default priors**
(``EDGE_SCENARIOS``): the credible interval of a predictive function at
covariates of the data, where the first study stays far from the hard
region and fits with the priors its truths came from.

- 300 replicates per scenario, replicate ``r`` of scenario ``s``
  simulated with seed ``48600 + 1000 s + r``; the fit is the family's
  ``fit_bayes`` with no priors given.
- Refusals are counted and printed; more than half of the replicates
  refused fails the scenario, as it would then say little.
- Of the fits made: no end of a 90% credible interval of a probability
  (``sf`` at the stated time and covariates; the probability of a
  failure at time 0; the cure fraction) may be outside [0, 1]; and each
  interval holds the truth in 0.90 +- 0.05 of the fits.
- These are intervals of a posterior with weak default priors,
  conditional on the fit not being refused, so their frequentist
  coverage is not guaranteed: a shortfall is reported with its numbers,
  not tuned away.

The edges:

- ``Distributional(Weibull)``: no parameter has an edge (each is on a
  log scale); the hard region is few failures for four parameters: 40
  units, 70% censored.
- ``ZeroInflated(Weibull)``: a probability of a failure at time 0 of
  0.03 (three in a hundred units), the same at both covariate values.
- ``PromotionTimeCure(Weibull)``: a cure fraction of 0.03 at ``z = 0``
  (``theta = 3.5``), followed to three times F0's scale.
- ``RoystonParmar`` (``df=3``) and ``RoystonParmarPH`` (``df=2``): 30
  and 40 units of a Weibull, more knots than that much data supports,
  so a share of the normal's draws are splines that fall somewhere.
- ``WeibullFrailty``: a gamma frailty of variance 0.1 in 30 groups of
  4, next to the model without frailty.
"""

import functools
import os
import warnings

import numpy as np
import pytest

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
    "surpyval/bayes/",
    "surpyval/univariate/parametric/distributions/beta.py",
    "surpyval/univariate/parametric/distributions/lognormal.py",
    "surpyval/univariate/parametric/distributions/normal.py",
    "surpyval/univariate/parametric/distributions/weibull.py",
    "surpyval/univariate/parametric/royston_parmar.py",
    "surpyval/univariate/regression/_fit_skeleton.py",
    "surpyval/univariate/regression/distributional/",
    "surpyval/univariate/regression/frailty/",
    "surpyval/univariate/regression/proportional_hazards/",
    "surpyval/univariate/regression/regression_data.py",
    "surpyval/univariate/regression/royston_parmar_regression.py",
)
#: The bounds this study covers (_covers.py).
COVERS = (
    *(
        covers(
            f"test_laplace_families_coverage[{name}]",
            f"{name}[bayes]",
            "param_cri",
            "credible",
        )
        for name in (
            "WeibullDistributional",
            "WeibullZeroInflated",
            "WeibullPromotionTimeCure",
            "WeibullFrailty",
        )
    ),
    *(
        covers(
            f"test_credible_intervals_of_functions[{name}]",
            f"{name}[bayes]",
            (*CURVES, "quantile_cri:qf"),
            "credible",
        )
        for name in (
            "WeibullDistributional",
            "WeibullZeroInflated",
            "WeibullPromotionTimeCure",
            "WeibullFrailty",
        )
    ),
    *(
        covers(
            f"test_laplace_families_near_the_edge[{name}]",
            f"{name}[bayes]",
            "cri:sf",
            "credible",
        )
        for name in (
            "WeibullDistributional",
            "WeibullZeroInflated",
            "WeibullPromotionTimeCure",
            "RoystonParmar",
            "RoystonParmarPH",
            "WeibullFrailty",
        )
    ),
    covers(
        "test_laplace_families_near_the_edge[WeibullPromotionTimeCure]",
        "WeibullPromotionTimeCure[bayes]",
        "cure_cri",
        "credible",
    ),
    covers(
        "test_laplace_families_near_the_edge[WeibullZeroInflated]",
        "WeibullZeroInflated[bayes]",
        "doa_cri",
        "credible",
    ),
)

pytestmark = pytest.mark.calibration

#: (Fewer replicates, and other seeds, for a look at the timings only:
#: neither is the study.)
REPS = smoke_reps(int(os.environ.get("LAPLACE_FAMILIES_REPS", "300")))
SEED_SHIFT = int(os.environ.get("LAPLACE_FAMILIES_SEED_SHIFT", "0"))
LEVEL = 0.90
TOLERANCE = 0.05
PRIOR_REFUSED = 0.10
EDGE_REFUSED = 0.50
PRIOR_SEED = 48100
EDGE_SEED = 48600


def _quiet(fit, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit(*args, **kwargs)


def _weibull(rng, scale, shape):
    """Weibull lives with the rows' scales and shapes."""
    return scale * (-np.log(rng.uniform(size=np.shape(scale)))) ** (1 / shape)


# ---------------------------------------------------------------------------
# 1. Truths drawn from the priors
# ---------------------------------------------------------------------------
def _distributional_data(theta, rng):
    """A Weibull whose scale and shape both move with the covariate
    (SurPyval's signs: a positive coefficient on the scale shortens
    lives, on the shape raises it); censored at the central model's 70%
    point at ``z = 0``."""
    alpha, beta, a_coef, b_coef = theta
    Z = np.linspace(-1.0, 1.0, 60)[:, None]
    scale = alpha * np.exp(-a_coef * Z[:, 0])
    shape = beta * np.exp(b_coef * Z[:, 0])
    life = _weibull(rng, scale, shape)
    stop = 100.0 * (-np.log(0.3)) ** (1 / 1.5)
    return (np.minimum(life, stop), Z, (life > stop).astype(int)), {}


def _zero_inflated_data(theta, rng):
    """Weibull lives, a share failed at time 0 whose logit moves with
    the covariate; censored at the central latency's 80% point."""
    alpha, beta, f0, a_coef, f_coef = theta
    Z = np.linspace(-1.0, 1.0, 80)[:, None]
    logit = np.log(f0 / (1 - f0)) + f_coef * Z[:, 0]
    dead = rng.uniform(size=80) < 1 / (1 + np.exp(-logit))
    life = _weibull(rng, alpha * np.exp(-a_coef * Z[:, 0]), beta)
    stop = 100.0 * (-np.log(0.2)) ** (1 / 1.5)
    x = np.where(dead, 0.0, np.minimum(life, stop))
    c = np.where(dead, 0, (life > stop).astype(int))
    return (x, Z, c), {}


def _promotion_time_data(theta, rng):
    """Promotion-time lives, ``S(t | z) = exp(-theta e^{b z} F0(t))``
    with a Weibull F0; followed to three times the central scale."""
    alpha, beta, ceiling, coef = theta
    Z = np.linspace(-1.0, 1.0, 100)[:, None]
    th = ceiling * np.exp(coef * Z[:, 0])
    f0 = -np.log(rng.uniform(size=100)) / th
    with np.errstate(divide="ignore"):
        life = np.where(
            f0 < 1.0,
            alpha * (-np.log1p(-np.minimum(f0, 1 - 1e-16))) ** (1 / beta),
            np.inf,
        )
    stop = 300.0
    return (np.minimum(life, stop), Z, (life > stop).astype(int)), {}


def _frailty_data(theta, rng):
    """40 groups of 5 with a gamma frailty of mean 1 and variance
    ``theta`` on a Weibull proportional hazards model; censored at the
    central model's 80% point at ``z = 0`` and a frailty of 1."""
    alpha, beta, coef, variance = theta
    G, m = 40, 5
    groups = np.repeat(np.arange(G), m)
    u = rng.gamma(1.0 / variance, variance, G)[groups]
    Z = np.tile(np.linspace(-1.0, 1.0, m), G)[:, None]
    rate = u * np.exp(coef * Z[:, 0])
    life = alpha * (-np.log(rng.uniform(size=G * m)) / rate) ** (1 / beta)
    stop = 100.0 * (-np.log(0.2)) ** (1 / 1.5)
    x, c = np.minimum(life, stop), (life > stop).astype(int)
    return (x, Z, c), {"groups": groups}


_BASELINE = {
    "alpha": sp.LogNormal.from_params([np.log(100.0), 0.3]),
    "beta": sp.LogNormal.from_params([np.log(1.5), 0.2]),
}

PRIOR_SCENARIOS = {
    "WeibullDistributional": dict(
        fitter=lambda: sp.Distributional(sp.Weibull),
        names=["alpha", "beta", "alpha_coef_0", "beta_coef_0"],
        priors={
            **_BASELINE,
            "alpha_coef_0": sp.Normal.from_params([0.0, 0.5]),
            "beta_coef_0": sp.Normal.from_params([0.0, 0.2]),
        },
        data=_distributional_data,
    ),
    "WeibullZeroInflated": dict(
        fitter=lambda: sp.ZeroInflated(sp.Weibull),
        names=["alpha", "beta", "f0", "alpha_coef_0", "f0_coef_0"],
        priors={
            **_BASELINE,
            "f0": sp.Beta.from_params([3.0, 9.0]),
            "alpha_coef_0": sp.Normal.from_params([0.0, 0.5]),
            "f0_coef_0": sp.Normal.from_params([0.0, 0.5]),
        },
        data=_zero_inflated_data,
    ),
    "WeibullPromotionTimeCure": dict(
        fitter=lambda: sp.PromotionTimeCure(sp.Weibull),
        names=["alpha", "beta", "theta", "theta_coef_0"],
        priors={
            **_BASELINE,
            "theta": sp.LogNormal.from_params([np.log(1.2), 0.3]),
            "theta_coef_0": sp.Normal.from_params([0.0, 0.5]),
        },
        data=_promotion_time_data,
    ),
    "WeibullFrailty": dict(
        fitter=lambda: sp.WeibullFrailty,
        names=["alpha", "beta", "coef_0", "theta"],
        priors={
            **_BASELINE,
            "coef_0": sp.Normal.from_params([0.0, 0.5]),
            "theta": sp.LogNormal.from_params([np.log(0.5), 0.4]),
        },
        data=_frailty_data,
    ),
}


#: The credible intervals of functions kept from a run's fits
#: (_credible.py), by the scenario.
FUNCTIONS: dict = {}


@functools.cache
def prior_coverage(name):
    """(each parameter's coverage over the fits made, the refusals, the
    fits' Pareto k) for a scenario of ``PRIOR_SCENARIOS``."""
    spec = PRIOR_SCENARIOS[name]
    s = list(PRIOR_SCENARIOS).index(name)
    names, priors = spec["names"], spec["priors"]
    hits = {k: [] for k in names}
    refused, ks = [], []
    for r in range(REPS):
        rng = np.random.default_rng(PRIOR_SEED + 1000 * s + r + SEED_SHIFT)
        theta = np.array(
            [float(priors[k].random(1, random_state=rng)[0]) for k in names]
        )
        (x, Z, c), more = spec["data"](theta, rng)
        try:
            model = _quiet(
                spec["fitter"]().fit_bayes, x, Z, c, priors=priors, **more
            )
        except ValueError as e:
            refused.append((r, str(e)[:120]))
            continue
        assert model.parameter_names == names
        ks.append(model.diagnostics["pareto_k"])
        for k, p in enumerate(names):
            lo, hi = model.param_cri(p, alpha_ci=1 - LEVEL)
            hits[p].append(lo <= theta[k] <= hi)
        FUNCTIONS.setdefault(name, []).append(
            intervals(model, regression_answers(name, theta))
        )
    return {k: float(np.mean(v)) for k, v in hits.items()}, refused, ks


# The cells (scenario, parameter) whose coverage fails its rule, kept as
# strict expected failures with their numbers: the maintainer's decision
# of 9 Dec 2026 (DECISIONS.md). The rule, seeds and sizes are unchanged.
# Only that cell's coverage is excused: every other cell of its scenario
# must pass, its scenario must refuse no fit (none was refused when it
# was recorded), an exception fails as it would anywhere, and the cell
# passing its rule fails too (the record is then out of date).
_FOUND = {
    ("WeibullDistributional", "alpha"): (
        "alpha's 90% coverage is 0.843, 253 of 300 replicates (seeds "
        "48100 + r; rule: 0.90 +- 0.05), with none refused; the misses "
        "are one-sided (the truth above the interval 32 times, below "
        "15). The scenario's other cells pass (beta 0.873, alpha_coef_0 "
        "0.907, beta_coef_0 0.923). It is the plain Laplace fit's "
        "shortfall: reweighted by importance sampling (importance=True) "
        "the same replicates cover 0.877, 0.900, 0.917 and 0.920, a "
        "change considered and deferred"
    ),
}


#: The coverage each recorded cell had when it was recorded (hits over
#: fits made): an excused cell may not fall further from 0.90 than this.
_RECORDED_COVER = {
    ("WeibullDistributional", "alpha"): 253 / 300,
    ("WeibullZeroInflated", "P(failed at 0) at z = 0"): 224 / 284,
    ("WeibullZeroInflated", "P(failed at 0) at z = 1"): 271 / 284,
    ("RoystonParmar", "sf(4)"): 237 / 286,
}


def _smoke_check(name, cover, refused, most_refused):
    """A smoke run's check of a scenario: the share refused and each
    cell's coverage by the smoke rule (``check_rate``); the records of
    the full run (``_FOUND``, ``_FOUND_EDGE``) are not compared."""
    check_rate(
        len(refused), REPS, most_refused, name + " refused", 0.0, "upper"
    )
    fitted = REPS - len(refused)
    for k, v in cover.items():
        check_rate(v * fitted, fitted, LEVEL, f"{name} {k}", 0.0)


def _no_worse(name, k, v):
    """An excused cell is on the same side of the level as recorded,
    and no further from it."""
    was = _RECORDED_COVER[(name, k)]
    assert np.sign(v - LEVEL) == np.sign(was - LEVEL), (
        f"{name}: {k}'s 90% coverage is {v:.3f}, on the other side of "
        f"{LEVEL} from the {was:.3f} recorded"
    )
    assert abs(v - LEVEL) <= abs(was - LEVEL) + 1e-12, (
        f"{name}: {k}'s 90% coverage is {v:.3f}, further from {LEVEL} "
        f"than the {was:.3f} recorded"
    )


def _check_prior(name, cover, refused):
    """The rule of a scenario of ``PRIOR_SCENARIOS``, with the cells of
    ``_FOUND`` reported as expected failures (``pytest.xfail``)."""
    recorded = {p for (n, p) in _FOUND if n == name}
    if recorded:
        assert not refused, (
            f"{name}: {len(refused)} of {REPS} refused, where none was "
            f"when its expected failure was recorded: {refused[:3]}"
        )
    assert (
        len(refused) <= PRIOR_REFUSED * REPS
    ), f"{name}: {len(refused)} of {REPS} refused: {refused[:3]}"
    bad, excused, stale = {}, [], []
    for k, v in cover.items():
        fails = abs(v - LEVEL) > TOLERANCE
        if fails and k in recorded:
            _no_worse(name, k, v)
            excused.append(f"{k}: 90% coverage {v:.3f}")
        elif fails:
            bad[k] = v
        elif k in recorded:
            stale.append(f"{k}: 90% coverage {v:.3f} now passes")
    assert not bad, f"{name}: 90% coverage {bad}"
    assert (
        not stale
    ), f"{name}: recorded as failing in _FOUND, but " + "; ".join(stale)
    if excused:
        # the cell still fails its rule: the scenario reports as an
        # expected failure, not as a pass
        why = [_FOUND[(name, said.split(":")[0])] for said in excused]
        every = ", ".join(f"{k} {v:.3f}" for k, v in cover.items())
        pytest.xfail(
            f"{name} ({len(refused)} of {REPS} refused; coverage {every}): "
            + "; ".join(excused)
            + ". "
            + " ".join(why)
        )


@pytest.mark.parametrize("name", list(PRIOR_SCENARIOS))
def test_laplace_families_coverage(name):
    cover, refused, ks = prior_coverage(name)
    print(
        f"{name}: {len(refused)} of {REPS} refused; coverage "
        + ", ".join(f"{k} {v:.3f}" for k, v in cover.items())
        + f"; Pareto k median {np.median(ks):.2f}"
    )
    if smoke_run():
        _smoke_check(name, cover, refused, PRIOR_REFUSED)
        return
    _check_prior(name, cover, refused)


@pytest.mark.parametrize("name", list(PRIOR_SCENARIOS))
def test_credible_intervals_of_functions(name):
    """``cri`` and ``quantile_cri`` of the same fits (_credible.py)."""
    prior_coverage(name)
    check_functions(name, FUNCTIONS[name])


def test_the_expected_failure_covers_one_cell_only(monkeypatch):
    """The check itself (no fit): with the recorded cell failing as
    recorded the scenario reports an expected failure (not a pass);
    another cell of that scenario failing, a refused fit, the recorded
    cell passing, the same coverage in another scenario, and an
    exception from a fit, each fails."""
    name = "WeibullDistributional"
    good = {
        "alpha": 0.90,
        "beta": 0.873,
        "alpha_coef_0": 0.907,
        "beta_coef_0": 0.923,
    }
    as_found = dict(good, alpha=253 / 300)
    with pytest.raises(pytest.xfail.Exception, match="coverage 0.843"):
        _check_prior(name, as_found, [])
    with pytest.raises(AssertionError, match="beta"):
        _check_prior(name, dict(as_found, beta=0.84), [])
    with pytest.raises(AssertionError, match="beta_coef_0"):
        _check_prior(name, dict(as_found, beta_coef_0=0.96), [])
    with pytest.raises(AssertionError, match="where none was"):
        _check_prior(name, as_found, [(3, "refused")])
    with pytest.raises(AssertionError, match="now passes"):
        _check_prior(name, good, [])
    with pytest.raises(AssertionError, match="further from 0.9"):
        _check_prior(name, dict(as_found, alpha=0.80), [])
    with pytest.raises(AssertionError, match="alpha"):
        _check_prior("WeibullFrailty", as_found, [])

    def raises(_):
        raise RuntimeError("an error in a fit")

    monkeypatch.setitem(globals(), "prior_coverage", raises)
    with pytest.raises(RuntimeError, match="an error in a fit"):
        test_laplace_families_coverage(name)


# ---------------------------------------------------------------------------
# 2. One truth near each family's edge, with the default priors
# ---------------------------------------------------------------------------
#: The time (and the covariates) at which each edge scenario's interval
#: of sf is checked.
EDGE_T = 8.0
EDGE_Z = (0.0, 1.0)


def _binary(n):
    return np.tile([0.0, 1.0], n // 2)[:, None]


def _edge_distributional(rng):
    """40 units of a Weibull (scale 10, shape 1.5) whose scale and shape
    move with a binary covariate (coefficients 0.4 and 0.2), 70%
    censored (at the 30% point of the ``z = 0`` units)."""
    Z = _binary(40)
    scale = 10.0 * np.exp(-0.4 * Z[:, 0])
    shape = 1.5 * np.exp(0.2 * Z[:, 0])
    life = _weibull(rng, scale, shape)
    stop = 10.0 * (-np.log(0.7)) ** (1 / 1.5)
    model = _quiet(
        sp.Distributional(sp.Weibull).fit_bayes,
        np.minimum(life, stop),
        Z,
        (life > stop).astype(int),
    )
    t = 0.5 * stop
    truth = {
        f"sf({t:.3g}) at z = {z:g}": float(
            np.exp(
                -((t / (10.0 * np.exp(-0.4 * z))) ** (1.5 * np.exp(0.2 * z)))
            )
        )
        for z in EDGE_Z
    }
    bands = {
        f"sf({t:.3g}) at z = {z:g}": model.cri(t, [[z]], alpha_ci=1 - LEVEL)
        for z in EDGE_Z
    }
    return truth, bands


def _edge_zero_inflated(rng):
    """100 units of a Weibull (scale 10, shape 2; the scale's
    coefficient 0.3), 3 in 100 failed at time 0 whatever the covariate;
    censored at 15."""
    Z = _binary(100)
    dead = rng.uniform(size=100) < 0.03
    life = _weibull(rng, 10.0 * np.exp(-0.3 * Z[:, 0]), 2.0)
    x = np.where(dead, 0.0, np.minimum(life, 15.0))
    c = np.where(dead, 0, (life > 15.0).astype(int))
    model = _quiet(sp.ZeroInflated(sp.Weibull).fit_bayes, x, Z, c)
    truth, bands = {}, {}
    for z in EDGE_Z:
        scale = 10.0 * np.exp(-0.3 * z)
        key = f"sf({EDGE_T:g}) at z = {z:g}"
        truth[key] = float(0.97 * np.exp(-((EDGE_T / scale) ** 2.0)))
        bands[key] = model.cri(EDGE_T, [[z]], alpha_ci=1 - LEVEL)
        key = f"P(failed at 0) at z = {z:g}"
        truth[key] = 0.03
        bands[key] = model.doa_cri([[z]], alpha_ci=1 - LEVEL)
    return truth, bands


def _edge_promotion_time(rng):
    """200 units, ``S(t | z) = exp(-3.5 e^{0.3 z} F0(t))`` with a
    Weibull F0 (scale 10, shape 2): a cure fraction of 0.03 at ``z =
    0``; followed to 30."""
    Z = _binary(200)
    th = 3.5 * np.exp(0.3 * Z[:, 0])
    f0 = -np.log(rng.uniform(size=200)) / th
    with np.errstate(divide="ignore"):
        life = np.where(
            f0 < 1.0,
            10.0 * (-np.log1p(-np.minimum(f0, 1 - 1e-16))) ** 0.5,
            np.inf,
        )
    x, c = np.minimum(life, 30.0), (life > 30.0).astype(int)
    model = _quiet(sp.PromotionTimeCure(sp.Weibull).fit_bayes, x, Z, c)
    truth, bands = {}, {}
    t = 4.0
    for z in EDGE_Z:
        ceiling = 3.5 * np.exp(0.3 * z)
        key = f"sf({t:g}) at z = {z:g}"
        truth[key] = float(np.exp(-ceiling * -np.expm1(-((t / 10.0) ** 2))))
        bands[key] = model.cri(t, [[z]], alpha_ci=1 - LEVEL)
        key = f"cure fraction at z = {z:g}"
        truth[key] = float(np.exp(-ceiling))
        bands[key] = model.cure_cri([[z]], alpha_ci=1 - LEVEL)
    return truth, bands


def _edge_royston_parmar(rng):
    """30 units of a Weibull (scale 10, shape 1.5), none censored, and a
    spline of three degrees of freedom (four knots)."""
    life = _weibull(rng, np.full(30, 10.0), 1.5)
    model = _quiet(sp.RoystonParmar.fit_bayes, life, df=3)
    truth, bands = {}, {}
    for t in (4.0, EDGE_T, 16.0):
        key = f"sf({t:g})"
        truth[key] = float(np.exp(-((t / 10.0) ** 1.5)))
        bands[key] = model.cri(t, alpha_ci=1 - LEVEL)
    return truth, bands


def _edge_royston_parmar_ph(rng):
    """40 units of a Weibull proportional hazards model (scale 10,
    shape 1.5, a binary covariate with coefficient 0.5), censored at
    16, and a spline of two degrees of freedom."""
    Z = _binary(40)
    life = _weibull(rng, 10.0 * np.exp(-0.5 * Z[:, 0] / 1.5), 1.5)
    x, c = np.minimum(life, 16.0), (life > 16.0).astype(int)
    model = _quiet(sp.RoystonParmarRegression(df=2).fit_bayes, x, Z, c)
    truth, bands = {}, {}
    for z in EDGE_Z:
        key = f"sf({EDGE_T:g}) at z = {z:g}"
        truth[key] = float(np.exp(-np.exp(0.5 * z) * (EDGE_T / 10.0) ** 1.5))
        bands[key] = model.cri(EDGE_T, [[z]], alpha_ci=1 - LEVEL)
    return truth, bands


def _marginal_gamma(s, variance):
    """The survival of a unit of a new group whose cumulative hazard at
    a frailty of 1 is ``s``, the gamma frailty averaged out."""
    return float((1.0 + variance * s) ** (-1.0 / variance))


def _edge_frailty(rng):
    """30 groups of 4 with a gamma frailty of variance 0.1 on a Weibull
    proportional hazards model (scale 10, shape 2, a binary covariate
    with coefficient 0.5); censored at 20."""
    G, m = 30, 4
    groups = np.repeat(np.arange(G), m)
    u = rng.gamma(1.0 / 0.1, 0.1, G)[groups]
    Z = _binary(G * m)
    rate = u * np.exp(0.5 * Z[:, 0])
    life = 10.0 * (-np.log(rng.uniform(size=G * m)) / rate) ** 0.5
    x, c = np.minimum(life, 20.0), (life > 20.0).astype(int)
    model = _quiet(sp.WeibullFrailty.fit_bayes, x, Z, c, groups=groups)
    truth, bands = {}, {}
    for z in EDGE_Z:
        key = f"sf({EDGE_T:g}) at z = {z:g}"
        truth[key] = _marginal_gamma(
            np.exp(0.5 * z) * (EDGE_T / 10.0) ** 2, 0.1
        )
        bands[key] = model.cri(EDGE_T, [[z]], alpha_ci=1 - LEVEL)
    return truth, bands


EDGE_SCENARIOS = {
    "WeibullDistributional": _edge_distributional,
    "WeibullZeroInflated": _edge_zero_inflated,
    "WeibullPromotionTimeCure": _edge_promotion_time,
    "RoystonParmar": _edge_royston_parmar,
    "RoystonParmarPH": _edge_royston_parmar_ph,
    "WeibullFrailty": _edge_frailty,
}


def near_the_edge(name):
    """(the coverage of each interval over the fits made, the number of
    fits with an interval end outside [0, 1], the refusals) for a
    scenario of ``EDGE_SCENARIOS``."""
    s = list(EDGE_SCENARIOS).index(name)
    hits, outside, refused = {}, 0, []
    for r in range(REPS):
        rng = np.random.default_rng(EDGE_SEED + 1000 * s + r + SEED_SHIFT)
        try:
            truth, bands = EDGE_SCENARIOS[name](rng)
        except ValueError as e:
            refused.append((r, str(e)[:100]))
            continue
        out = False
        for key, band in bands.items():
            lo, hi = (float(v) for v in np.ravel(band))
            out = out or not (0.0 <= lo <= 1.0 and 0.0 <= hi <= 1.0)
            hits.setdefault(key, []).append(lo <= truth[key] <= hi)
        outside += int(out)
    cover = {k: float(np.mean(v)) for k, v in hits.items()}
    return cover, outside, refused


# The edge study's cells kept as strict expected failures, as
# ``_FOUND`` (the maintainer's decision of 9 Dec 2026, DECISIONS.md),
# with the number of fits refused when they were recorded: a scenario
# with a recorded cell must refuse exactly that many.
_FOUND_EDGE_REFUSED = {"WeibullZeroInflated": 16, "RoystonParmar": 14}
_ZERO_INFLATED_EDGE = (
    "The interval of the probability of a failure at time 0 is decided "
    "by the count of failures at 0 in that group of 50 (truth 0.03): "
    "with 0 to 2 every interval holds 0.03, with 3 or more none does. "
    "Accepted as a known shortfall with a warning where a group has no "
    "failure at 0 (the posterior there is the prior's); the default "
    "prior is unchanged"
)
_FOUND_EDGE = {
    ("RoystonParmar", "sf(4)"): (
        "sf(4): 90% coverage 0.829, 237 of the 286 fits made (300 "
        "replicates, seeds 48600 + 3000 + r, 14 refused; rule: 0.90 +- "
        "0.05); the truth below the interval in 29 fits, above in 20. "
        "On the same 300 data sets the maximum-likelihood fit's own 90% "
        "Wald bound (cb) covers 0.843 (recorded with the finding in "
        "DECISIONS.md, 7 Dec 2026; not computed by this study). Accepted "
        "as a recorded small-sample property of the model on 30 units "
        "(five coefficients), not an engine error: the maintainer's "
        "decision of 9 Dec 2026, under the bounds principle (textbook "
        "methods kept as defined, their coverage documented)"
    ),
    ("WeibullZeroInflated", "P(failed at 0) at z = 0"): (
        "P(failed at 0) at z = 0: 90% coverage 0.789, 224 of the 284 "
        "fits made (300 replicates, seeds 48600 + 1000 + r, 16 refused; "
        "rule: 0.90 +- 0.05). " + _ZERO_INFLATED_EDGE
    ),
    ("WeibullZeroInflated", "P(failed at 0) at z = 1"): (
        "P(failed at 0) at z = 1: 90% coverage 0.954, 271 of the 284 "
        "fits made (300 replicates, seeds 48600 + 1000 + r, 16 refused; "
        "rule: 0.90 +- 0.05). " + _ZERO_INFLATED_EDGE
    ),
}


def _check_edge(name, cover, outside, refused):
    """The rule of a scenario of ``EDGE_SCENARIOS``, with the cells of
    ``_FOUND_EDGE`` reported as expected failures (``pytest.xfail``)."""
    recorded = {k for (n, k) in _FOUND_EDGE if n == name}
    if recorded:
        assert len(refused) == _FOUND_EDGE_REFUSED[name], (
            f"{name}: {len(refused)} of {REPS} refused, where "
            f"{_FOUND_EDGE_REFUSED[name]} were when its expected "
            f"failures were recorded: {refused[:3]}"
        )
    assert (
        len(refused) <= EDGE_REFUSED * REPS
    ), f"{len(refused)} of {REPS} refused: {refused[:3]}"
    assert outside == 0, f"{outside} fits with an interval outside [0, 1]"
    bad, excused, stale = {}, [], []
    for k, v in cover.items():
        fails = abs(v - LEVEL) > TOLERANCE
        if fails and k in recorded:
            _no_worse(name, k, v)
            excused.append(k)
        elif fails:
            bad[k] = v
        elif k in recorded:
            stale.append(f"{k}: 90% coverage {v:.3f} now passes")
    assert not bad, f"{name}: 90% coverage {bad}"
    assert (
        not stale
    ), f"{name}: recorded as failing in _FOUND_EDGE, but " + "; ".join(stale)
    if excused:
        # the cells still fail their rule: the scenario reports as an
        # expected failure, not as a pass
        every = ", ".join(f"{k} {v:.3f}" for k, v in cover.items())
        pytest.xfail(
            f"{name} ({len(refused)} of {REPS} refused, {outside} outside "
            f"[0, 1]; coverage {every}): "
            + " ".join(
                f"{k}: 90% coverage {cover[k]:.3f}. {_FOUND_EDGE[(name, k)]}"
                for k in excused
            )
        )


@pytest.mark.parametrize("name", list(EDGE_SCENARIOS))
def test_laplace_families_near_the_edge(name):
    cover, outside, refused = near_the_edge(name)
    fitted = REPS - len(refused)
    print(
        f"{name} near its edge: {len(refused)} of {REPS} refused; of the "
        f"{fitted} fitted, {outside} with an interval end outside [0, 1]; "
        "coverage of " + ", ".join(f"{k}: {v:.3f}" for k, v in cover.items())
    )
    if smoke_run():
        assert outside == 0, f"{outside} fits with an interval outside [0, 1]"
        _smoke_check(name, cover, refused, EDGE_REFUSED)
        return
    _check_edge(name, cover, outside, refused)


def test_the_edge_expected_failures_cover_their_cells_only(monkeypatch):
    """The check itself (no fit): with the zero-inflated scenario's two
    cells failing as recorded it reports an expected failure (not a
    pass); its sf cells failing, a different number refused, an
    interval end outside [0, 1], one recorded cell passing, both
    passing, the same coverage in another scenario, and an exception
    from a fit, each fails. Likewise for the Royston-Parmar scenario's
    sf(4) cell, its sf(8) and sf(16) cells still checked."""
    if smoke_run():
        # the records below are of the full run's 300 replicates
        monkeypatch.setitem(globals(), "REPS", 300)
    name = "WeibullZeroInflated"
    refused = [(r, "refused") for r in range(16)]
    as_found = {
        "sf(8) at z = 0": 0.908,
        "P(failed at 0) at z = 0": 224 / 284,
        "sf(8) at z = 1": 0.923,
        "P(failed at 0) at z = 1": 271 / 284,
    }
    with pytest.raises(pytest.xfail.Exception, match="0.789.*0.954"):
        _check_edge(name, as_found, 0, refused)
    one = dict(as_found, **{"P(failed at 0) at z = 1": 0.90})
    with pytest.raises(AssertionError, match="z = 1: 90% coverage 0.900 now"):
        _check_edge(name, one, 0, refused)
    with pytest.raises(AssertionError, match="sf"):
        _check_edge(
            name, dict(as_found, **{"sf(8) at z = 0": 0.84}), 0, refused
        )
    with pytest.raises(AssertionError, match="where 16 were"):
        _check_edge(name, as_found, 0, refused[:15])
    with pytest.raises(AssertionError, match="where 16 were"):
        _check_edge(name, as_found, 0, refused + [(99, "refused")])
    with pytest.raises(AssertionError, match="outside"):
        _check_edge(name, as_found, 1, refused)
    passing = {k: 0.90 for k in as_found}
    with pytest.raises(AssertionError, match="now passes"):
        _check_edge(name, passing, 0, refused)
    worse = dict(as_found, **{"P(failed at 0) at z = 1": 0.97})
    with pytest.raises(AssertionError, match="further from 0.9"):
        _check_edge(name, worse, 0, refused)
    flipped = dict(as_found, **{"P(failed at 0) at z = 1": 0.846})
    with pytest.raises(AssertionError, match="other side of 0.9"):
        _check_edge(name, flipped, 0, refused)
    with pytest.raises(AssertionError, match="P\\(failed at 0\\)"):
        _check_edge("WeibullPromotionTimeCure", as_found, 0, refused)

    # the Royston-Parmar scenario: only its sf(4) cell is excused
    name = "RoystonParmar"
    refused = [(r, "refused") for r in range(14)]
    as_found = {"sf(4)": 237 / 286, "sf(8)": 0.885, "sf(16)": 0.864}
    with pytest.raises(pytest.xfail.Exception, match="sf\\(4\\).*0.829"):
        _check_edge(name, as_found, 0, refused)
    with pytest.raises(AssertionError, match="sf\\(8\\)"):
        _check_edge(name, dict(as_found, **{"sf(8)": 0.84}), 0, refused)
    with pytest.raises(AssertionError, match="sf\\(16\\)"):
        _check_edge(name, dict(as_found, **{"sf(16)": 0.96}), 0, refused)
    with pytest.raises(AssertionError, match="where 14 were"):
        _check_edge(name, as_found, 0, refused[:13])
    with pytest.raises(AssertionError, match="outside"):
        _check_edge(name, as_found, 1, refused)
    with pytest.raises(AssertionError, match="now passes"):
        _check_edge(name, dict(as_found, **{"sf(4)": 0.90}), 0, refused)
    with pytest.raises(AssertionError, match="further from 0.9"):
        _check_edge(name, dict(as_found, **{"sf(4)": 0.80}), 0, refused)
    with pytest.raises(AssertionError, match="sf\\(4\\)"):
        _check_edge("RoystonParmarPH", as_found, 0, refused)

    def raises(_):
        raise RuntimeError("an error in a fit")

    monkeypatch.setitem(globals(), "near_the_edge", raises)
    with pytest.raises(RuntimeError, match="an error in a fit"):
        test_laplace_families_near_the_edge(name)
