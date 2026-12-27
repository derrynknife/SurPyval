"""Coverage of the bounds on the curves that the semi-parametric regressions
predict, and on their quantiles (``cb``, ``quantile_cb``): the case (or
cluster) bootstrap's, and Lin and Ying's Wald ones.

A bootstrap of a step function is weakest at its ends, where the curve rests
on a few units, so each curve is checked at an early time (where 5% have
failed), at its median and at a late one (where a tenth to a fifth of the
units still run), and at the B10 life and the median life. The truths are
closed forms, or an integral over the random effect, of the models the lives
are simulated from (not with the package); the covariate is binary, the
curves those of ``z = 0``, or of ``z = 1`` for the models with a random
effect and the causes:

- Proportional odds: 150 units, failure odds of ``(t / 10)^2 exp(-0.6 z)``,
  censored uniformly on (5, 40).
- Accelerated failure time (Buckley-James; the Gehan rank fit): 150 units,
  ``log T = 2.3 + 0.5 z + 0.4 e``, ``e`` normal, censored uniformly on
  (5, 40).
- Random effects: 40 groups of 4, a cumulative hazard of
  ``u (t / 10)^2 exp(0.5 z)``, ``u`` gamma of variance 0.5 (``CoxFrailty``)
  or log-normal with a log standard deviation of 0.6 (``CoxMixedEffects``),
  censored uniformly on (4, 30).
- Two causes: 200 units, constant rates of ``0.05 exp(0.6 z)`` and 0.04,
  censored uniformly on (5, 40): the first cause's incidence.
- Additive hazards: 200 units, a rate of ``0.05 + 0.05 z``, censored
  uniformly on (5, 40).

Checked at 90%, 199 resamples: 400 replicates of the Wald bounds, 200 of the
case bootstraps, 100 of the cluster bootstraps.

The seeds, replicates, sizes and tolerances (the suite's) were fixed before
any run of this file.

The additive model's Wald bounds are checked on their default scale and, on
the same samples, on the log-log one, which was the default when the study was
written. The default since, ``"mixed"``, covers more than it says at the two
early points (``WIDE``): it takes each end from the scale that falls short
there least, and is the wider for it
(``scripts/studies/additive_band_scale_3.py``).
"""

import warnings

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from surpyval import (
    AdditiveHazards,
    BuckleyJames,
    CoxFrailty,
    CoxMixedEffects,
    ProportionalOdds,
    RankAFT,
)
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._functions import (
    check_lines,
    replicates,
    with_truth,
)
from surpyval.tests.calibration._montecarlo import smoke_reps
from surpyval.univariate.competing_risks import (
    CompetingRisksProportionalHazards,
)

#: The code this study checks (.github/calibration_plan.py).
MODULES = (
    "surpyval/diagnostics/mixin.py",
    "surpyval/univariate/competing_risks/regression/",
    "surpyval/univariate/regression/",
    "surpyval/utils/quantile_bounds.py",
)
CURVE = ("cb:sf", "quantile_cb:qf")
#: The bounds this study covers (_covers.py).
COVERS = (
    covers("test_additive_hazards", "AdditiveHazards", CURVE, "wald"),
    covers("test_case_bootstrap", "ProportionalOdds", CURVE, "bootstrap"),
    covers("test_case_bootstrap", "BuckleyJames", CURVE, "bootstrap"),
    covers("test_case_bootstrap", "RankAFT", CURVE, "bootstrap"),
    covers("test_case_bootstrap", "AdditiveHazards", CURVE, "bootstrap"),
    covers(
        "test_case_bootstrap",
        "CompetingRisksProportionalHazards[Cox]",
        "cb:cif",
        "bootstrap",
    ),
    covers("test_cluster_bootstrap", "CoxFrailty", CURVE, "bootstrap"),
    covers("test_cluster_bootstrap", "CoxMixedEffects", CURVE, "bootstrap"),
)

REPS = smoke_reps(400)
REPS_CASE = smoke_reps(200, smoke=8)
REPS_CLUSTER = smoke_reps(100, smoke=4)
SEED = 160209
P = np.array([0.1, 0.5])
AT = ("early", "at its median", "late", "B10", "median life")
#: The lines known to cover more than the rule allows (``check_lines``).
WIDE = {
    f"AdditiveHazards Wald, {at}": (
        coverage,
        "The default scale's bounds are cautious where few have failed; "
        "bound_type='log-log' holds the level here",
    )
    for at, coverage in (("early", 0.9675), ("B10", 0.965))
}

# The survival of each model's asked-for unit, and a late time
_U, _WEIGHT = np.polynomial.hermite.hermgauss(60)


def _odds_sf(t):
    return 1 / (1 + (t / 10) ** 2)


def _aft_sf(t):
    return norm.sf((np.log(t) - 2.3) / 0.4)


def _gamma_sf(t):
    return (1 + 0.5 * np.exp(0.5) * (t / 10) ** 2) ** -2.0


def _lognormal_sf(t):
    u = np.exp(np.sqrt(2) * 0.6 * _U)
    each = np.exp(-u * np.exp(0.5) * (t / 10) ** 2)
    return float(_WEIGHT @ each) / np.sqrt(np.pi)


def _incidence(t):
    a, b = 0.05 * np.exp(0.6), 0.04
    return a / (a + b) * (1 - np.exp(-(a + b) * t))


def _additive_sf(t):
    return np.exp(-0.05 * t)


def _targets(sf, late):
    """The times asked for and the truths of a curve ``sf``."""
    lives = [
        brentq(lambda t, q=q: sf(t) - 1 + q, 1e-6, 500)
        for q in (0.05, 0.1, 0.5)
    ]
    times = np.array([lives[0], lives[2], late])
    return times, [*(float(sf(t)) for t in times), lives[1], lives[2]]


ODDS = _targets(_odds_sf, 20.0)
AFT = _targets(_aft_sf, 15.0)
GAMMA = _targets(_gamma_sf, 13.0)
LOGNORMAL = _targets(_lognormal_sf, 12.0)
ADDITIVE = _targets(_additive_sf, 25.0)
CAUSE_AT = np.array([0.7, 6.0, 15.0])


def _open(bounds):
    """An end the data do not reach is the end of time."""
    ends = np.array(bounds, dtype=float)
    ends[..., 0] = np.nan_to_num(ends[..., 0], nan=0.0)
    ends[..., 1] = np.nan_to_num(ends[..., 1], nan=np.inf)
    return ends


def _seen(rng, x, low, high):
    end = rng.uniform(low, high, x.size)
    return np.minimum(x, end), (x > end).astype(int)


def _binary(n):
    return (np.arange(n) % 2).astype(float)


def _odds(r):
    rng, z = np.random.default_rng([SEED, 1, r]), _binary(150)
    u = rng.random(150)
    x = 10 * np.sqrt(u / (1 - u) * np.exp(0.6 * z))
    x, c = _seen(rng, x, 5, 40)
    return ProportionalOdds.fit(x, z[:, None], c=c)


def _aft(fitter, r):
    rng, z = np.random.default_rng([SEED, 2, r]), _binary(150)
    x = np.exp(2.3 + 0.5 * z + 0.4 * rng.normal(size=150))
    x, c = _seen(rng, x, 5, 40)
    return fitter.fit(x, z[:, None], c=c)


def _additive(k, r):
    rng, z = np.random.default_rng([SEED, k, r]), _binary(200)
    x, c = _seen(rng, rng.exponential(size=200) / (0.05 + 0.05 * z), 5, 40)
    return AdditiveHazards.fit(x, z[:, None], c=c)


def _causes(r):
    rng, z = np.random.default_rng([SEED, 4, r]), _binary(200)
    a = rng.exponential(1 / (0.05 * np.exp(0.6 * z)))
    b = rng.exponential(25.0, 200)
    x, c = _seen(rng, np.minimum(a, b), 5, 40)
    e = np.where(c == 1, None, np.where(a < b, "a", "b"))
    return CompetingRisksProportionalHazards.fit(x, z[:, None], e)


def _grouped(fitter, r):
    rng = np.random.default_rng([SEED, 5 if fitter is CoxFrailty else 6, r])
    g, z = np.repeat(np.arange(40), 4), _binary(160)
    if fitter is CoxFrailty:
        u = rng.gamma(2.0, 0.5, 40)
    else:
        u = np.exp(0.6 * rng.normal(size=40))
    H = rng.exponential(size=160) / (u[g] * np.exp(0.5 * z))
    x, c = _seen(rng, 10 * np.sqrt(H), 4, 30)
    return fitter.fit(x, z[:, None], c=c, groups=g)


def _curve(model, z, target, **how):
    """The bounds at the times and at the lives."""
    return np.vstack(
        [
            model.cb(target[0], [z], alpha_ci=0.1, **how),
            _open(model.quantile_cb(P, [z], alpha_ci=0.1, **how)),
        ]
    )


def _wald(r):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _additive(3, r)
        return np.vstack(
            [
                _curve(model, 0.0, ADDITIVE),
                _curve(model, 0.0, ADDITIVE, bound_type="log-log"),
            ]
        )


def _case(r):
    how = {"method": "bootstrap", "n_boot": 199, "random_state": r}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.vstack(
            [
                _curve(_odds(r), 0.0, ODDS, **how),
                _curve(_aft(BuckleyJames, r), 0.0, AFT, **how),
                _curve(_aft(RankAFT, r), 0.0, AFT, **how),
                _curve(_additive(7, r), 0.0, ADDITIVE, **how),
                _causes(r).cb(CAUSE_AT, [1.0], "a", alpha_ci=0.1, **how),
            ]
        )


def _cluster(r):
    how = {"method": "bootstrap", "n_boot": 199, "random_state": r}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.vstack(
            [
                _curve(_grouped(CoxFrailty, r), 1.0, GAMMA, **how),
                _curve(_grouped(CoxMixedEffects, r), 1.0, LOGNORMAL, **how),
            ]
        )


def test_additive_hazards():
    out = replicates(_wald, list(range(REPS)))
    labels = [f"AdditiveHazards Wald, {at}" for at in AT]
    labels += [f"AdditiveHazards Wald log-log, {at}" for at in AT]
    check_lines(with_truth(out, ADDITIVE[1] * 2), labels, 0.9, WIDE)


def test_case_bootstrap():
    out = replicates(_case, list(range(REPS_CASE)))
    models = (
        ("ProportionalOdds", ODDS),
        ("BuckleyJames", AFT),
        ("RankAFT", AFT),
        ("AdditiveHazards", ADDITIVE),
    )
    labels = [f"{name} bootstrap, {at}" for name, _ in models for at in AT]
    labels += [f"Causes bootstrap, incidence at {t:g}" for t in CAUSE_AT]
    truth = [v for _, target in models for v in target[1]]
    truth += [_incidence(t) for t in CAUSE_AT]
    check_lines(with_truth(out, truth), labels, 0.9)


def test_cluster_bootstrap():
    out = replicates(_cluster, list(range(REPS_CLUSTER)))
    labels = [
        f"{name} bootstrap, {at}"
        for name in ("CoxFrailty", "CoxMixedEffects")
        for at in AT
    ]
    check_lines(with_truth(out, GAMMA[1] + LOGNORMAL[1]), labels, 0.9)
