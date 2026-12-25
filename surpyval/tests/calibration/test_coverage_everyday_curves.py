"""Coverage of the default 95% bounds on the curves people read most.

Each is the Wald interval at its default ``bound_type`` (the Kaplan-Meier
summaries also by empirical likelihood, ``method="lr"``), at fixed times,
on data simulated from a model whose truth is known in closed form.

- **Kaplan-Meier summaries**: the median, the 25% quantile, and the mean
  and restricted mean to 15 (``mean_cb(tau=15)``, ``rmst(tau=15)``), on
  the design of ``test_coverage_nonparametric``: Weibull(10, 1.5),
  n = 100, censored uniformly on (0, 25).
- **Cox's survival curve**: ``CoxPH.cb`` at 3, 6 and 12 and Z = (1, 0.5);
  the proportional hazards design of ``test_coverage_regression`` (n =
  200, a 0/1 and a normal covariate, coefficients 0.7 and -0.5, uniform
  censoring on (0, 25)). Stratified: the same in two strata of 100, with
  baseline scales 10 and 15, the curve of each stratum.
- **Aalen's survival curve**: ``AalenAdditive.cb`` at 3, 6 and 10 and Z =
  (1, 0.5); hazard the Weibull(10, 1.5) one plus 0.05 and 0.03 times a
  0/1 covariate and the size of a normal one, n = 200, censored uniformly
  on (0, 25).
- **Cox-Aalen's survival curve**: ``CoxAalen.cb`` at 1, 3 and 6 and Z =
  (1, 0.5), on the data of ``test_coverage_cox_aalen`` (n = 400).
- **Competing risks**: the all-cause survival ``cb(on="sf")`` at 40, 80
  and 110, by both estimators (``how=``), on the wear or shock design of
  ``test_coverage_nonparametric``, n = 200.
- **Multi-state occupancy**: ``MultiState.cb`` for every state at 2, 5 and
  10 from the start, 200 units; illness-death with constant hazards
  (healthy -> ill 0.10, healthy -> dead 0.05, ill -> dead 0.20), followed
  to a uniform (10, 20) end. ``MultiStateProportionalHazards.cb``: 300
  units, half with a covariate that multiplies every hazard by
  ``exp(0.5)``, asked about at Z = 1.
- **Mean cumulative functions**: 50 items with a gamma frailty of mean 1
  and variance 0.5 on a power-law process, watched to a uniform (10, 20)
  end, at 3, 6 and 9: ``NonParametricCounting.mcf_cb`` (mean count
  ``(t / 5)^1.2``) and ``CauseSpecificMCF.mcf_cb`` (a second cause, ``t /
  8``, with the same frailty). ``CauseSpecificAndersenGill``: 100 items, a
  0/1 covariate with coefficients 0.5 and -0.3 on the two causes, its
  ``cif_cb`` of each cause and ``total_cif_cb``, at Z = 1.

1000 replicates each, replicate ``r`` of study ``k`` from the seed
``[160101, k, r]``. The rule is ``check_coverage``'s: within three Monte
Carlo standard errors plus 0.01 of 0.95 (0.95 +- 0.031), a nan bound a
miss. The designs, seeds, replicates, times and the rule were fixed before
any run. The first run of the Kaplan-Meier summaries stopped, with no
result, at a sample whose largest time was below 15 with the estimate
still above 0: the package refuses the mean to 15 there. Such a sample now
counts as a miss of the mean and the restricted mean, as the rule has it
for an interval that was not produced, and the number of them is printed;
nothing else was changed.
"""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.multistate import MultiState, MultiStateProportionalHazards
from surpyval.recurrent import (
    CauseSpecificAndersenGill,
    CauseSpecificMCF,
    NonParametricCounting,
)
from surpyval.tests._helpers import random_right_censoring
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._functions import (
    Truth,
    check_lines,
    replicates,
    with_truth,
)
from surpyval.tests.calibration._montecarlo import smoke_reps
from surpyval.tests.calibration.test_coverage_cox_aalen import (
    BETA as COX_AALEN_BETA,
)
from surpyval.tests.calibration.test_coverage_cox_aalen import (
    _simulate as _cox_aalen_data,
)
from surpyval.tests.calibration.test_coverage_multistate_parametric import (
    _spells,
)
from surpyval.tests.calibration.test_coverage_nonparametric import (
    _wear_or_shock,
)
from surpyval.tests.calibration.test_coverage_regression import (
    _ah,
    _covariates,
    _ph,
)
from surpyval.univariate.competing_risks import CompetingRisks
from surpyval.univariate.regression import CoxAalen

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/multistate/",
    "surpyval/recurrent/",
    "surpyval/univariate/competing_risks/",
    "surpyval/univariate/nonparametric/",
    "surpyval/univariate/regression/",
)
#: The bounds this study covers (_covers.py).
COVERS = (
    *(
        covers(
            f"test_kaplan_meier_summaries[{method}]",
            "KaplanMeier",
            ("median_cb", "quantile_cb:qf", "mean_cb", "rmst"),
            method,
        )
        for method in ("wald", "lr")
    ),
    covers("test_cox_survival_curve", "CoxPH", "cb:sf", "wald"),
    covers(
        "test_stratified_cox_survival_curve",
        "CoxPH[strata]",
        "cb:sf",
        "wald",
    ),
    covers("test_aalen_survival_curve", "AalenAdditive", "cb:sf", "wald"),
    covers("test_cox_aalen_survival_curve", "CoxAalen", "cb:sf", "wald"),
    *(
        covers(
            f"test_competing_risks_survival[{how}]",
            f"CompetingRisks[{how}]",
            "cb:sf",
            "wald",
        )
        for how in ("Nelson-Aalen", "Kaplan-Meier")
    ),
    covers("test_occupancy", "MultiState", "cb:occupancy", "wald"),
    covers(
        "test_occupancy_with_a_covariate",
        "MultiStateProportionalHazards",
        "cb:occupancy",
        "wald",
    ),
    covers("test_mean_count", "NonParametricCounting", "mcf_cb:mcf", "wald"),
    covers(
        "test_mean_count_by_cause", "CauseSpecificMCF", "mcf_cb:mcf", "wald"
    ),
    covers(
        "test_mean_count_by_cause_with_a_covariate",
        "CauseSpecificAndersenGill",
        ("cif_cb:cif", "total_cif_cb:total_cif"),
        "wald",
    ),
)

pytestmark = pytest.mark.calibration

REPS = smoke_reps(1000)
SEED = 160101
LEVEL = 0.95


def _rng(study, r):
    warnings.simplefilter("ignore")  # (in the replicate's own process)
    return np.random.default_rng([SEED, study, r])


#: The lines that miss the rule, kept as strict expected failures of that
#: line alone: ``{line: (coverage, why)}``. The fresh samples are an
#: investigation, not the study.
RECORDED = {
    "CauseSpecificAndersenGill b cif(9)": (
        0.916,
        "Recorded 25 December 2026: 0.916 against a lower limit of 0.919. "
        "Mostly chance, with a small-sample shortfall of about a point: "
        "0.938 on 4,000 fresh samples, 0.945 with 400 items (2,000 "
        "samples)",
    ),
    "MultiStateProportionalHazards ill at 10": (
        0.981,
        "Recorded 25 December 2026: 0.981 against an upper limit of "
        "0.9807. A slightly wide interval: 0.974 on 4,000 fresh samples",
    ),
}


def _check(one, truth, labels, *args):
    """Run ``one((r, *args))``, whose rows are ``[lower, upper]``."""
    out = replicates(one, [(r, *args) for r in range(REPS)])
    check_lines(with_truth(out, truth), labels, LEVEL, RECORDED)


# --- Kaplan-Meier's summaries ----------------------------------------------
TAU = 15.0


def _km(job):
    r, method = job
    rng = _rng(1, r)  # (the same data by both methods)
    t = 10.0 * rng.weibull(1.5, 100)
    x, c = random_right_censoring(t, rng, 25.0)
    model = sp.KaplanMeier.fit(x, c=c)
    out = [
        np.ravel(model.median_cb(method=method)),
        np.ravel(model.quantile_cb(0.25, method=method)),
    ]
    try:
        area = model.rmst(TAU, method=method)
        out += [
            np.ravel(model.mean_cb(TAU, method=method)),
            [area["lower"], area["upper"]],
        ]
    except ValueError as error:
        # (no unit watched to TAU: no interval, so nan, a miss)
        if "past the largest observed time" not in str(error):
            raise
        out += [[np.nan, np.nan], [np.nan, np.nan]]
    return out


@pytest.mark.parametrize("method", ["wald", "lr"])
def test_kaplan_meier_summaries(method):
    life = Truth(lambda t: (t / 10.0) ** 1.5, 200.0)
    area = life.rmst(TAU)
    _check(
        _km,
        [life.qf(0.5), life.qf(0.25), area, area],
        [
            f"KaplanMeier {what} {method}"
            for what in ("median_cb", "quantile_cb(0.25)", "mean_cb", "rmst")
        ],
        method,
    )


# --- the regressions' survival curves --------------------------------------
BETA = np.array([0.7, -0.5])
ADDED = np.array([0.05, 0.03])
ASKED = np.array([1.0, 0.5])
TIMES = np.array([3.0, 6.0, 12.0])
SCALES = (10.0, 15.0)


def _cox(job):
    rng = _rng(2, job[0])
    Z = _covariates(rng)
    t = _ph(rng, Z, np.exp(Z @ BETA))
    x, c = random_right_censoring(t, rng, 25.0)
    return sp.CoxPH.fit(x=x, Z=Z, c=c).cb(TIMES, ASKED)


def _cox_truth(scale):
    return np.exp(-((TIMES / scale) ** 1.5) * np.exp(ASKED @ BETA))


def test_cox_survival_curve():
    _check(_cox, _cox_truth(10.0), [f"CoxPH sf({t:g})" for t in TIMES])


def _cox_strata(job):
    rng = _rng(3, job[0])
    Z = _covariates(rng)
    strata = np.repeat([0, 1], len(Z) // 2)
    t = _ph(rng, Z, np.exp(Z @ BETA)) * np.array(SCALES)[strata] / 10.0
    x, c = random_right_censoring(t, rng, 25.0)
    model = sp.CoxPH.fit(x=x, Z=Z, c=c, strata=strata)
    return np.concatenate([model.cb(TIMES, ASKED, stratum=s) for s in (0, 1)])


def test_stratified_cox_survival_curve():
    _check(
        _cox_strata,
        np.concatenate([_cox_truth(scale) for scale in SCALES]),
        [f"CoxPH stratum {s} sf({t:g})" for s in (0, 1) for t in TIMES],
    )


AALEN_TIMES = np.array([3.0, 6.0, 10.0])


def _aalen(job):
    rng = _rng(4, job[0])
    Z = np.abs(_covariates(rng))
    x, c = random_right_censoring(_ah(rng, Z, ADDED), rng, 25.0)
    return sp.AalenAdditive.fit(x, Z, c=c).cb(AALEN_TIMES, ASKED)


def test_aalen_survival_curve():
    H = (AALEN_TIMES / 10.0) ** 1.5 + (ASKED @ ADDED) * AALEN_TIMES
    _check(
        _aalen, np.exp(-H), [f"AalenAdditive sf({t:g})" for t in AALEN_TIMES]
    )


COX_AALEN_TIMES = np.array([1.0, 3.0, 6.0])


def _cox_aalen(job):
    x, c, Z = _cox_aalen_data(_rng(5, job[0]))
    return CoxAalen.fit(x, Z, c=c, additive=[1]).cb(COX_AALEN_TIMES, ASKED)


def test_cox_aalen_survival_curve():
    t = COX_AALEN_TIMES
    H = np.exp(COX_AALEN_BETA * ASKED[0]) * (
        0.2 * t + 0.3 * ASKED[1] * np.minimum(t, 2.0)
    )
    _check(_cox_aalen, np.exp(-H), [f"CoxAalen sf({u:g})" for u in t])


# --- competing risks and multi-state models --------------------------------
RISK_TIMES = np.array([40.0, 80.0, 110.0])


def _risks(job):
    r, how = job
    x, e = _wear_or_shock(_rng(6, r), 200)  # (the same data by both)
    return CompetingRisks.fit(x, e, how=how).cb(RISK_TIMES, on="sf")


@pytest.mark.parametrize("how", ["Nelson-Aalen", "Kaplan-Meier"])
def test_competing_risks_survival(how):
    t = RISK_TIMES
    _check(
        _risks,
        np.exp(-((t / 100.0) ** 3) - t / 150.0),
        [f"CompetingRisks {how} sf({u:g})" for u in t],
        how,
    )


STATES = ("healthy", "ill", "dead")
STATE_TIMES = np.array([2.0, 5.0, 10.0])
RATES = {"01": 0.10, "02": 0.05, "12": 0.20}
TRANSITIONS = [("healthy", "ill"), ("healthy", "dead"), ("ill", "dead")]


def _occupancy_truth(times):
    """Constant hazards: healthy ``exp(-(a + b) t)``, ill ``a (exp(-(a +
    b) t) - exp(-d t)) / (d - a - b)``, dead the rest; every state's
    times in turn."""
    a, b, d = (RATES[k] * times for k in ("01", "02", "12"))
    well = np.exp(-(a + b))
    ill = a * (well - np.exp(-d)) / (d - a - b)
    return np.concatenate([well, ill, 1 - well - ill])


def _occupancy_labels(name):
    return [f"{name} {s} at {t:g}" for s in STATES for t in STATE_TIMES]


def _multistate(job):
    pars = {k: (1 / rate, 1.0) for k, rate in RATES.items()}
    x, e, state, tl, i = _spells(pars, 200, _rng(7, job[0]))
    model = MultiState.fit(
        x=x, e=e, state=state, tl=tl, i=i, transitions=TRANSITIONS
    )
    return np.concatenate([model.cb(STATE_TIMES, s) for s in STATES])


def test_occupancy():
    _check(
        _multistate,
        _occupancy_truth(STATE_TIMES),
        _occupancy_labels("MultiState"),
    )


def _multistate_ph(job):
    rng = _rng(8, job[0])
    parts, Zs = [], []
    for z in (0.0, 1.0):
        pars = {k: (np.exp(-0.5 * z) / v, 1.0) for k, v in RATES.items()}
        part = _spells(pars, 150, rng)
        parts.append((*part[:4], part[4] + 150 * int(z)))
        Zs.append(np.full(part[0].size, z))
    x, e, state, tl, i = (np.concatenate(column) for column in zip(*parts))
    model = MultiStateProportionalHazards.fit(
        x=x,
        Z=np.concatenate(Zs)[:, None],
        e=e,
        state=state,
        tl=tl,
        i=i,
        transitions=TRANSITIONS,
    )
    return np.concatenate([model.cb(STATE_TIMES, [1.0], s) for s in STATES])


def test_occupancy_with_a_covariate():
    # (every hazard times exp(0.5): the clock runs that much faster)
    _check(
        _multistate_ph,
        _occupancy_truth(np.exp(0.5) * STATE_TIMES),
        _occupancy_labels("MultiStateProportionalHazards"),
    )


# --- mean cumulative functions ---------------------------------------------
COUNT_TIMES = np.array([3.0, 6.0, 9.0])
CAUSES = {"a": (5.0, 1.2), "b": (8.0, 1.0)}
EFFECTS = {"a": 0.5, "b": -0.3}


def _mean(cause, times=COUNT_TIMES, z=0.0):
    scale, shape = CAUSES[cause]
    return (times / scale) ** shape * np.exp(EFFECTS[cause] * z)


def _counts(rng, items, causes, z):
    """Rows of ``items`` watched items: each cause's events by inversion
    of its mean count, times the item's frailty (shared by the causes),
    and a censored row at the end of its watch."""
    frailty = rng.gamma(2.0, 0.5, items)
    end = rng.uniform(10.0, 20.0, items)
    table = []
    for k in range(items):
        rows = []
        for cause in causes:
            scale, shape = CAUSES[cause]
            rate = frailty[k] * np.exp(EFFECTS[cause] * z[k])
            total = rate * (end[k] / scale) ** shape
            u = total * rng.uniform(size=rng.poisson(total))
            rows += [(t, cause) for t in scale * (u / rate) ** (1 / shape)]
        for t, cause in sorted(rows):
            table.append((t, k, 0, cause))
        table.append((end[k], k, 1, None))
    x, i, c, e = zip(*table)
    return np.array(x), np.array(i), np.array(c), np.array(e, dtype=object)


def _mcf(job):
    x, i, c, _ = _counts(_rng(9, job[0]), 50, "a", np.zeros(50))
    return NonParametricCounting.fit(x, i, c).mcf_cb(COUNT_TIMES)


def test_mean_count():
    _check(
        _mcf,
        _mean("a"),
        [f"NonParametricCounting mcf({t:g})" for t in COUNT_TIMES],
    )


def _mcf_causes(job):
    x, i, c, e = _counts(_rng(10, job[0]), 50, "ab", np.zeros(50))
    model = CauseSpecificMCF.fit(x=x, i=i, c=c, e=e)
    return np.concatenate([model.mcf_cb(COUNT_TIMES, k) for k in "ab"])


def test_mean_count_by_cause():
    _check(
        _mcf_causes,
        np.concatenate([_mean("a"), _mean("b")]),
        [
            f"CauseSpecificMCF {k} mcf({t:g})"
            for k in "ab"
            for t in COUNT_TIMES
        ],
    )


def _andersen_gill(job):
    z = np.repeat([0.0, 1.0], 50)
    x, i, c, e = _counts(_rng(11, job[0]), 100, "ab", z)
    model = CauseSpecificAndersenGill.fit(x=x, Z=z[i][:, None], i=i, c=c, e=e)
    one = np.array([1.0])
    return np.concatenate(
        [model.cif_cb(COUNT_TIMES, one, k) for k in "ab"]
        + [model.total_cif_cb(COUNT_TIMES, one)]
    )


def test_mean_count_by_cause_with_a_covariate():
    a, b = _mean("a", z=1.0), _mean("b", z=1.0)
    _check(
        _andersen_gill,
        np.concatenate([a, b, a + b]),
        [
            f"CauseSpecificAndersenGill {k} cif({t:g})"
            for k in ("a", "b", "total")
            for t in COUNT_TIMES
        ],
    )
