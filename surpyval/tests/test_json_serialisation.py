"""Strict-JSON serialisation, ``to_json(with_data=True)`` and checked
class readers, for every serialisable model.

- Strict JSON: ``to_dict`` used to hand ``inf``/``-inf``/``nan`` to
  ``json``, which writes the non-standard ``Infinity``/``NaN`` literals
  that strict parsers (JavaScript, many databases) reject. Now every
  non-finite float is written as ``null`` and recorded under
  ``"non_finite"`` (JSON Pointers by kind), and every reader restores it.
  Dictionaries written before (schema 0/1, holding the literals) still
  load.
- ``to_json(path, with_data=True)`` mirrors ``to_dict(with_data=True)``
  for the models that store their data.
- A class's own ``from_dict`` applies the checks of ``surpyval.from_dict``
  (schema, missing entry named, parameter bounds): it used to skip them.

The round trip is checked for one model of every registered class (and
the variants that carry non-finite values) through
``json.dumps(allow_nan=False)`` / ``json.loads``, comparing every public
method of the restored model with the original's.
"""

import contextlib
import copy
import dataclasses
import functools
import hashlib
import inspect
import json
import pickle
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import surpyval
from surpyval import (
    AalenAdditive,
    AcceleratedLife,
    AdditiveHazards,
    BuckleyJames,
    CoxAalen,
    CoxPH,
    InstantlyOccurs,
    KaplanMeier,
    LandmarkCox,
    MixtureModel,
    NelsonAalen,
    NeverOccurs,
    NonParametric,
    Parametric,
    ProportionalOdds,
    QuantileRegression,
    RankAFT,
    RoystonParmar,
    SurpyvalData,
    Turnbull,
    Weibull,
    WeibullFrailty,
    WeibullPH,
)
from surpyval.bayes import prior as sp_prior
from surpyval.life_models import Power
from surpyval.multistate import (
    MultiState,
    MultiStateProportionalHazards,
    PanelMultiState,
    PanelMultiStateRegression,
    ParametricMultiState,
    ParametricMultiStateRegression,
    ParametricPanelMultiState,
    ParametricPanelMultiStateRegression,
)
from surpyval.serialisation import (
    _PARAMETERIZATIONS,
    _TAGGED_MODELS,
    NON_FINITE_KEY,
    decode_non_finite,
    encode_non_finite,
    required_schema,
)
from surpyval.tests._shared_fits import once
from surpyval.tests.conformance.registry_fixtures import (
    ms_count_data,
    ms_data,
    panel_data,
    relative_data,
    relative_reg_data,
)

# -- data ---------------------------------------------------------------------

X0 = [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 11.0]
C0 = [0, 0, 1, 0, 0, 1, 0, 0]


def _semipar_data(seed=0, n=60):
    rng = np.random.default_rng(seed)
    Z = rng.normal(0, 1, (n, 2))
    lin = 0.3 * Z[:, 0] - 0.2 * Z[:, 1]
    x = np.abs(rng.weibull(1.5, n) * 20 * np.exp(-lin)) + 0.5
    c = (rng.random(n) < 0.2).astype(int)
    return x, Z, c


def _cr_data(seed=0, n=80):
    rng = np.random.default_rng(seed)
    Z = rng.normal(0, 1, (n, 2))
    x = np.abs(rng.weibull(1.3, n) * 15) + 0.2
    e = rng.choice([1, 2], n)
    c = (rng.random(n) < 0.2).astype(int)
    e = np.where(c == 1, None, e)
    return x, Z, e, c


def _recurrent_marked_data(seed=5, n_items=12):
    rng = np.random.default_rng(seed)
    xs, ii, cc, es = [], [], [], []
    for item in range(n_items):
        for _ in range(int(rng.integers(2, 5))):
            xs.append(float(rng.uniform(0, 400)))
            ii.append(item)
            cc.append(0)
            es.append(rng.choice(["A", "B"]))
        xs.append(400.0)
        ii.append(item)
        cc.append(1)
        es.append(None)
    return (
        np.array(xs),
        np.array(ii),
        np.array(cc),
        np.array(es, dtype=object),
    )


def _pi_data(seed=0, n_items=12):
    rng = np.random.default_rng(seed)
    xs, ii, cc, ZZ = [], [], [], []
    for item in range(n_items):
        z = rng.normal(0, 1)
        for _ in range(int(rng.integers(2, 6))):
            xs.append(float(rng.uniform(0, 500)))
            ii.append(item)
            cc.append(0)
            ZZ.append([z])
        xs.append(500.0)
        ii.append(item)
        cc.append(1)
        ZZ.append([z])
    return np.array(xs), np.array(ii), np.array(cc), np.array(ZZ)


def _recurrent_cox(fitter, **kw):
    """A semi-parametric recurrent-event regression on the
    proportional-intensity data (Andersen-Gill, Prentice-Williams-Peterson
    or Wei-Lin-Weissfeld: one model class, RecurrentCoxModel)."""
    x, i, c, Z = _pi_data()
    return fitter.fit(x, Z, i=i, c=c, **kw)


def _mixture_cure():
    """A mixture-cure regression: 2 in 5 units at z = 0 and 3 in 5 at
    z = 1 never fail and are still running at 60, far past the lives;
    a covariate on both the incidence and the latency's scale."""
    rng = np.random.default_rng(11)
    z = np.tile([0.0, 1.0], 60)
    life = 10.0 * np.exp(-0.4 * z) * rng.weibull(2.0, z.size)
    cured = rng.random(z.size) < np.where(z == 0, 0.4, 0.6)
    x = np.where(cured, 60.0, life)
    return surpyval.WeibullMixtureCure.fit(x, z, c=cured.astype(int))


def _promotion_time_cure():
    """A promotion-time cure regression on the mixture-cure data: the
    covariate on theta."""
    rng = np.random.default_rng(11)
    z = np.tile([0.0, 1.0], 60)
    life = 10.0 * np.exp(-0.4 * z) * rng.weibull(2.0, z.size)
    cured = rng.random(z.size) < np.where(z == 0, 0.4, 0.6)
    x = np.where(cured, 60.0, life)
    return surpyval.WeibullPromotionTimeCure.fit(x, z, c=cured.astype(int))


def _equivalence():
    """An equivalent time scale: hours and starts at three start rates,
    one start worth 10 hours, a third still running."""
    rng = np.random.default_rng(13)
    rate = rng.choice([0.02, 0.1, 0.5], 150)
    life = 2000.0 * rng.weibull(2.0, 150) / (1.0 + 10.0 * rate)
    end = rng.uniform(300.0, 2000.0, 150)
    h = np.minimum(life, end)
    return surpyval.WeibullEquivalence.fit(
        h, rate * h, c=(life > end).astype(int)
    )


def _equivalence_covariates():
    """The same with a formula: half of the units age 1.5 times as
    fast."""
    rng = np.random.default_rng(17)
    rate = rng.choice([0.02, 0.1, 0.5], 150)
    duty = np.tile(["cool", "hot"], 75)
    life = 2000.0 * rng.weibull(2.0, 150) / (1.0 + 10.0 * rate)
    h = np.where(duty == "hot", life / 1.5, life)
    df = pd.DataFrame({"h": h, "s": rate * h, "duty": duty})
    return surpyval.WeibullEquivalence.fit_from_df(
        df, "h", x2_col="s", formula="duty"
    )


def _service_ageing():
    """Items that age faster the longer since a service, at intervals of
    1, 2, 3 and 5."""
    true = surpyval.WeibullServiceAgeing.from_params([20, 4, 0.3])
    every = np.repeat([1.0, 2.0, 3.0, 5.0], 20)
    x = true.random(80, every, random_state=14)
    services = [np.arange(e, t, e) for e, t in zip(every, x)]
    return surpyval.WeibullServiceAgeing.fit(x, services)


def _service_ageing_unbounded():
    """A power rate with p fitted, one item never serviced and the last to
    fail: a likelihood with no upper limit."""
    true = surpyval.WeibullServiceAgeing.from_params([20, 4, 0.25])
    every = np.repeat([1.0, 2.0, 3.0, 5.0], 25)
    x = true.random(100, every, random_state=11)
    services = [np.arange(e, t, e) for e, t in zip(every, x)]
    return surpyval.WeibullServiceAgeing.fit(
        np.append(x, 9.5), [*services, []], rate="power"
    )


def _zero_inflated():
    """A zero-inflated regression: 1 unit in 10 at z = 0 and 1 in 5 at
    z = 1 fail at time 0; a covariate on both f0 and the latency's
    scale."""
    rng = np.random.default_rng(12)
    z = np.tile([0.0, 1.0], 60)
    life = 10.0 * np.exp(-0.4 * z) * rng.weibull(2.0, z.size)
    doa = rng.random(z.size) < np.where(z == 0, 0.1, 0.2)
    return surpyval.WeibullZeroInflated.fit(np.where(doa, 0.0, life), z)


def _interval_cox():
    """An interval-censored Cox fit: lives seen between inspections two
    apart, a few exactly, one right censored."""
    rng = np.random.default_rng(13)
    z = np.tile([0.0, 1.0], 30)
    life = 10.0 * np.exp(-0.4 * z) * rng.weibull(1.5, z.size)
    lo = 2.0 * np.floor(life / 2.0)
    x = np.column_stack([lo, lo + 2.0])
    c = np.full(z.size, 2)
    x[::5] = life[::5, None]
    c[::5] = 0
    x[7] = [lo[7], lo[7]]
    c[7] = 1
    return surpyval.IntervalCoxPH.fit(x, z, c=c)


def _cox_npmle():
    """CoxPH's full-likelihood route: inspected lives with two causes,
    some units entering late, some right truncated."""
    rng = np.random.default_rng(14)
    z = np.tile([0.0, 1.0], 30)
    life = 10.0 * np.exp(-0.4 * z) * rng.weibull(1.5, z.size)
    lo = 2.0 * np.floor(life / 2.0)
    x = np.column_stack([lo, lo + 2.0])
    c = np.full(z.size, 2)
    e = np.where(np.arange(z.size) % 3 == 0, "wear", "crack").astype(object)
    x[::5] = life[::5, None]
    c[::5] = 0
    x[7] = [lo[7], lo[7]]
    c[7] = 1
    e[7] = None
    return surpyval.CoxPH.fit(x, z, c=c, e=e)


def _process_data(seed=2, monotone=False):
    rng = np.random.default_rng(seed)
    xs, ys, ii = [], [], []
    for u in range(8):
        t = np.arange(0, 20, 2.0)
        inc = rng.normal(1.0, 0.5 if monotone else 1.0, t.size)
        if monotone:
            inc = np.abs(inc)
        xs.append(t)
        ys.append(np.cumsum(inc))
        ii.append(np.full(t.size, u))
    return tuple(np.concatenate(z) for z in (xs, ys, ii))


def _forest_data(seed=0, n=60):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, 2))
    x = rng.exponential(np.exp(-Z @ np.array([0.9, -0.6]))) * 15 + 1
    c = (rng.uniform(size=n) < 0.2).astype(int)
    return x, Z, c


# -- one builder per model (and per non-finite-carrying variant) --------------


def _degradation():
    from surpyval.degradation import DegradationAnalysis

    rng = np.random.default_rng(0)
    x = np.tile(np.arange(100, 1100, 100), 4).astype(float)
    y = 10 + np.repeat([0.31, 0.28, 0.44, 0.37], 10) * x
    y = y + rng.normal(0, 1, x.size)
    return DegradationAnalysis.fit(x, y, np.repeat([1, 2, 3, 4], 10), 150)


def _frailty():
    rng = np.random.default_rng(1)
    xs, cs, zs, gs = [], [], [], []
    for g in range(20):
        u = rng.gamma(1 / 0.6, 0.6)
        for _ in range(5):
            z = rng.normal()
            t = 20 * (-np.log(rng.uniform()) / (np.exp(0.8 * z) * u)) ** (
                1 / 1.8
            )
            xs.append(min(t, 40))
            cs.append(0 if t <= 40 else 1)
            zs.append(z)
            gs.append(g)
    return WeibullFrailty.fit(
        x=np.array(xs),
        c=np.array(cs),
        Z=np.array(zs).reshape(-1, 1),
        groups=np.array(gs),
    )


def _sampled_cox(name):
    """The conformance suite's fit to a sampled cohort."""
    from surpyval.tests.conformance.registry_fixtures import (
        case_cohort_data,
        nested_case_control_data,
    )

    if name == "case_cohort":
        return CoxPH.fit_case_cohort(**case_cohort_data())
    return CoxPH.fit_nested_case_control(**nested_case_control_data())


def _cox_frailty():
    from surpyval import CoxFrailty
    from surpyval.datasets import load_kidney

    df = load_kidney()
    return CoxFrailty.fit(
        df["time"],
        Z=np.column_stack([df["age"], df["sex"] == 2]),
        c=1 - df["status"],
        groups=df["id"],
    )


def _cox_mixed_effects():
    from surpyval import CoxMixedEffects, RandomEffect
    from surpyval.datasets import load_kidney

    df = load_kidney()
    Z = np.column_stack([df["age"], df["sex"] == 2])
    strata = np.arange(len(df)) % 2
    return CoxMixedEffects.fit(
        df["time"],
        Z=Z,
        c=1 - df["status"],
        strata=strata,
        random_effects=RandomEffect(df["id"], slopes=[1]),
    )


def _joint():
    from surpyval import WeibullJointPH
    from surpyval.tests.univariate.joint._fleet import fleet

    return WeibullJointPH.fit(fleet(40, seed=3))


def _destructive():
    from surpyval.degradation import DestructiveDegradation

    rng = np.random.default_rng(1)
    x = np.repeat([10.0, 20.0, 30.0, 40.0], 6)
    y = np.exp(4.0 - 0.02 * x + rng.normal(0, 0.1, 24))
    c = np.zeros(24, dtype=int)
    c[0] = 1
    return DestructiveDegradation.fit(x, y, threshold=20, c=c)


def _dabrowska():
    from surpyval.multivariate import Dabrowska

    x = np.array([[1.0, 2.0], [2.0, 1.0], [3.0, 4.0], [4.0, 3.0]])
    c = np.array([[0, 0], [0, 1], [1, 0], [0, 0]])
    return Dabrowska.fit(x, c=c, n=[1, 2, 1, 1])


def _bivariate_turnbull():
    from surpyval.multivariate import BivariateTurnbull

    xl = np.array([[0.0, 2.0], [1.0, 0.0], [2.0, 3.0], [1.0, 1.0]])
    xr = np.array([[2.0, 4.0], [3.0, 2.0], [4.0, 5.0], [2.0, 3.0]])
    c = np.array([[2, 2], [2, 2], [1, 1], [2, 2]])
    return BivariateTurnbull.fit(xl, c=c, xl=xl, xr=xr)


def _copula_with_km_margin():
    from surpyval.multivariate import Clayton

    # An uncensored Kaplan-Meier margin ends with H = inf and an undefined
    # (nan) Greenwood term: the nested margin dict carries its own record.
    return Clayton.from_params(
        2.0,
        margins=[
            KaplanMeier.fit([1.0, 2.0, 3.0, 4.0, 5.0]),
            Weibull.from_params([10, 2]),
        ],
    )


def _copula_regression():
    from surpyval import WeibullAFT, WeibullPH
    from surpyval.multivariate import CopulaRegression, Frank

    rng = np.random.default_rng(1)
    Z = rng.normal(size=(60, 1))
    group = np.repeat([0.0, 1.0], 30)
    shared = rng.exponential(size=60)
    x = [10.0, 20.0] * np.sqrt(shared[:, None] + rng.exponential(size=(60, 2)))
    return CopulaRegression.fit(
        x,
        Z=[Z, np.column_stack([Z, group])],
        copula=Frank,
        margins=[WeibullPH, WeibullAFT],
        Z_dependence=group,
    )


def _accelerated_life():
    rng = np.random.default_rng(7)
    xs, Zs = [], []
    for s in (1.0, 2.0, 3.0, 4.0):
        xs.append(500.0 * s**-1.2 * rng.weibull(2.2, 20))
        Zs.append(np.full(20, s))
    return AcceleratedLife(Weibull, Power).fit(
        x=np.concatenate(xs), Z=np.concatenate(Zs).reshape(-1, 1)
    )


def _cox_delayed_entry():
    x, Z, c = _semipar_data(1)
    tl = np.where(np.arange(x.size) % 3 == 0, 0.2, -np.inf)
    return CoxPH.fit(x, Z, c=c, tl=np.minimum(tl, x - 0.1))


def _mixture():
    rng = np.random.default_rng(4)
    x = np.concatenate([rng.weibull(3, 40) * 8, rng.weibull(4, 40) * 40])
    model = MixtureModel(dist=Weibull, m=2)
    model.fit(x=x)
    return model


def _tree():
    from surpyval.ml.forest.tree import SurvivalTree

    x, Z, c = _forest_data()
    np.random.seed(1)
    return SurvivalTree.fit(x=x, Z=Z, c=c, kind="weibull", max_depth=2)


def _forest():
    from surpyval.ml.forest.forest import RandomSurvivalForest

    x, Z, c = _forest_data()
    np.random.seed(1)
    return RandomSurvivalForest.fit(x=x, Z=Z, c=c, n_trees=2, max_depth=2)


def _build(name):
    from surpyval.degradation import GammaProcess, WienerProcess
    from surpyval.recurrent import (
        AndersenGill,
        CrowAMSAA,
        GeneralizedRenewal,
        GhoshLin,
        JointFrailty,
        LloydLipow,
        NonParametricCounting,
        PanelCountMCF,
        PanelCountRegression,
        PrenticeWilliamsPeterson,
        ProportionalIntensityARA,
        ProportionalIntensityHPP,
        RecurrentCoxFrailty,
        TerminalMCF,
        WeiLinWeissfeld,
    )
    from surpyval.recurrent.competing_risks import (
        CauseSpecificAndersenGill,
        CauseSpecificFrailty,
        CauseSpecificMCF,
        CauseSpecificNHPP,
        CauseSpecificProportionalIntensity,
    )
    from surpyval.univariate.competing_risks import (
        CompetingRisks,
        CompetingRisksProportionalHazards,
        FineGray,
        ParametricCompetingRisks,
        ParametricCompetingRisksRegression,
    )

    builders = {
        "parametric": lambda: Weibull.fit(X0, C0),
        "parametric_truncated": lambda: Weibull.fit(
            X0, C0, tl=[1, 1, 2, 2, 0, 0, 0, 0]
        ),
        "parametric_lfp_zi": lambda: Weibull.fit(
            [0, 0, 3, 4, 5, 6, 7, 8, 9],
            c=[0, 0, 0, 0, 0, 0, 0, 1, 1],
            lfp=True,
            zi=True,
        ),
        # with counts (n > 1), so a reader that loses them shows
        "parametric_offset": lambda: Weibull.fit(
            [13, 14, 15, 16, 17, 18], n=[1, 2, 1, 3, 1, 2], offset=True
        ),
        "kaplan_meier": lambda: KaplanMeier.fit(X0, C0),
        # every unit dies: H ends at inf, the Greenwood term at nan
        "kaplan_meier_uncensored": lambda: KaplanMeier.fit(X0),
        "nelson_aalen_truncated": lambda: NelsonAalen.fit(
            [3, 4, 5, 6, 7, 8], tl=[1, 1, 2, 2, 0, 0]
        ),
        "turnbull": lambda: Turnbull.fit(
            [[1, 2], [3, np.inf], [5, 6], [4, 8], [7, 9], [2, 10]]
        ),
        "parametric_regression": lambda: WeibullPH.fit(*_semipar_data()[:2]),
        "distributional_regression": lambda: (
            surpyval.WeibullDistributional.fit(*_semipar_data()[:2])
        ),
        "mixture_cure": _mixture_cure,
        "promotion_time_cure": _promotion_time_cure,
        "equivalence": _equivalence,
        "equivalence covariates": _equivalence_covariates,
        "service ageing": _service_ageing,
        "service ageing unbounded": _service_ageing_unbounded,
        "zero_inflated": _zero_inflated,
        "accelerated_life": _accelerated_life,
        "cox": lambda: CoxPH.fit(*_semipar_data(1)[:2]),
        "cox_delayed_entry": _cox_delayed_entry,
        "frailty": _frailty,
        "case_cohort": lambda: _sampled_cox("case_cohort"),
        "nested_case_control": lambda: _sampled_cox("nested_case_control"),
        "cox_frailty": _cox_frailty,
        "cox_mixed_effects": _cox_mixed_effects,
        "additive_hazards": lambda: AdditiveHazards.fit(*_semipar_data(2)[:2]),
        "aalen_additive": lambda: AalenAdditive.fit(
            *_semipar_data(5)[:2], c=_semipar_data(5)[2]
        ),
        "buckley_james": lambda: BuckleyJames.fit(*_semipar_data(3)[:2]),
        "cox_aalen": lambda: CoxAalen.fit(*_semipar_data(3)[:2], additive=[0]),
        "rank_aft": lambda: RankAFT.fit(*_semipar_data(3)[:2]),
        "quantile_regression": lambda: QuantileRegression.fit(
            *_semipar_data(3)
        ),
        "proportional_odds": lambda: ProportionalOdds.fit(*_semipar_data(4)),
        "interval_cox": _interval_cox,
        "cox_npmle": _cox_npmle,
        "mixture": _mixture,
        "royston_parmar": lambda: RoystonParmar.fit(
            np.random.default_rng(1).weibull(2, 60) * 10, df=3
        ),
        "fine_gray": lambda: FineGray.fit(
            *_cr_data()[:3], c=_cr_data()[3], event=1
        ),
        "cr_proportional_hazards": lambda: (
            CompetingRisksProportionalHazards.fit(
                *_cr_data()[:3], c=_cr_data()[3]
            )
        ),
        "parametric_competing_risks": lambda: ParametricCompetingRisks.fit(
            _cr_data()[0], _cr_data()[2], c=_cr_data()[3]
        ),
        "parametric_competing_risks_regression": lambda: (
            ParametricCompetingRisksRegression.fit(
                *_cr_data()[:3], c=_cr_data()[3]
            )
        ),
        "competing_risks": lambda: CompetingRisks.fit(
            np.abs(np.random.default_rng(3).weibull(1.3, 40) * 15) + 0.2,
            np.random.default_rng(4).choice([1, 2], 40),
        ),
        "interval_competing_risks": lambda: CompetingRisks.fit(
            [[0, 2], [0, 2], [2, 4], [1, 5], [3, 3], [4, np.inf]],
            ["a", "b", "a", "b", "a", None],
        ),
        "multistate": lambda: MultiState.fit(**ms_data()),
        "multistate_cox": lambda: MultiStateProportionalHazards.fit(
            **ms_data(True)
        ),
        "multistate_cox_shared": lambda: MultiStateProportionalHazards.fit(
            **ms_data(True),
            shared={0: [("healthy", "dead"), ("ill", "dead")]},
            proportional_baselines=[("healthy", "dead"), ("ill", "dead")],
        ),
        "multistate_parametric": lambda: ParametricMultiState.fit(**ms_data()),
        "multistate_parametric_regression": lambda: (
            ParametricMultiStateRegression.fit(**ms_data(True))
        ),
        "landmark_cox": lambda: LandmarkCox.fit(
            SurpyvalData(
                x=np.abs(np.random.default_rng(5).weibull(1.3, 40) * 6) + 0.2,
                Z=np.random.default_rng(6).integers(0, 2, (40, 1)),
            ),
            at=[0, 1, 2],
            horizon=4,
            baseline="pooled",
        ),
        "multistate_parametric_reset": lambda: ParametricMultiState.fit(
            **ms_data(), clock="reset"
        ),
        "multistate_parametric_regression_reset": lambda: (
            ParametricMultiStateRegression.fit(**ms_data(True), clock="reset")
        ),
        "multistate_panel": lambda: PanelMultiState.fit(**panel_data()),
        "multistate_panel_regression": lambda: (
            PanelMultiStateRegression.fit(**panel_data(True))
        ),
        "multistate_panel_parametric": lambda: (
            ParametricPanelMultiState.fit(
                **panel_data(), dist=surpyval.Exponential
            )
        ),
        "multistate_panel_parametric_regression": lambda: (
            ParametricPanelMultiStateRegression.fit(
                **panel_data(True), model=surpyval.ExponentialPH
            )
        ),
        "cause_specific_mcf": lambda: CauseSpecificMCF.fit(
            np.array([5, 10, 15, 4, 9, 12, 20], dtype=float),
            np.array([1, 1, 1, 2, 2, 3, 3]),
            np.array([0, 0, 1, 0, 1, 0, 1]),
            e=np.array(["A", "B", "A", "A", "B", "B", "A"]),
        ),
        "cause_specific_nhpp": lambda: CauseSpecificNHPP.fit(
            *_recurrent_marked_data()[:3], e=_recurrent_marked_data()[3]
        ),
        "cause_specific_proportional_intensity": lambda: (
            CauseSpecificProportionalIntensity.fit(
                _recurrent_marked_data()[0],
                (np.asarray(_recurrent_marked_data()[1]) % 3).astype(float),
                i=_recurrent_marked_data()[1],
                c=_recurrent_marked_data()[2],
                e=_recurrent_marked_data()[3],
                baseline=CrowAMSAA,
            )
        ),
        "cause_specific_frailty": lambda: (
            CauseSpecificFrailty.fit(
                _recurrent_marked_data()[0],
                (np.asarray(_recurrent_marked_data()[1]) % 3).astype(float),
                i=_recurrent_marked_data()[1],
                c=_recurrent_marked_data()[2],
                e=_recurrent_marked_data()[3],
                baseline=CrowAMSAA,
            )
        ),
        "cause_specific_andersen_gill": lambda: (
            CauseSpecificAndersenGill.fit(
                _recurrent_marked_data()[0],
                (np.asarray(_recurrent_marked_data()[1]) % 3).astype(float),
                i=_recurrent_marked_data()[1],
                c=_recurrent_marked_data()[2],
                e=_recurrent_marked_data()[3],
            )
        ),
        "joint_frailty": lambda: JointFrailty.fit(
            **JointFrailty.from_params(
                (10.0, 1.2), (20.0, 1.5), 0.5, 1.0, beta=[0.5], gamma=[0.3]
            ).random(
                80,
                end=15.0,
                Z=(np.arange(80) % 2)[:, None].astype(float),
                random_state=1,
            )
        ),
        "shared_frailty": lambda: CrowAMSAA.fit(
            _frailty_fleet(),
            np.repeat(np.arange(6), [2, 2, 3, 4, 9, 12]),
            (_frailty_fleet() == 60).astype(int),
            frailty="gamma",
        ),
        "nested_frailty": lambda: CrowAMSAA.fit(
            _frailty_fleet(),
            np.repeat(np.arange(6), [2, 2, 3, 4, 9, 12]),
            (_frailty_fleet() == 60).astype(int),
            frailty="gamma",
            cluster={k: k // 2 for k in range(6)},
            nested=True,
        ),
        "discrete_growth": lambda: LloydLipow.fit(
            [6, 5, 4, 3, 3, 2], [10, 10, 10, 10, 10, 10]
        ),
        "binomial_regression": lambda: surpyval.BinomialRegression.fit(
            [3, 6, 11, 2],
            [100, 100, 100, 80],
            [[10.0, 0], [20, 1], [30, 0], [15, 1]],
        ),
        "binomial_firth": lambda: surpyval.BinomialRegression.fit(
            [0, 6, 11, 0],
            [100, 100, 100, 80],
            [[10.0, 0], [20, 1], [30, 1], [15, 0]],
            firth=True,
        ),
        "discrete_time_regression": lambda: (
            surpyval.DiscreteTimeRegression.fit(
                [3, 5, 2, 8, 4, 6, 1, 7, 3, 9, 5, 2],
                [1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 1],
                [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0],
                tl=[0, 1, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0],
            )
        ),
        "competing_risks_frailty": lambda: (
            surpyval.CompetingRisksFrailty.fit(
                [2, 5, 3, 8, 1, 2, 9, 6, 4, 7, 12, 10],
                [1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 1],
                ["a", "b", "a", None, "a", "b"]
                + ["b", None, "a", "b", None, "a"],
                groups=[1, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4],
                tl=[0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 2, 0],
            )
        ),
        "discrete_time_causes": lambda: (
            surpyval.DiscreteTimeCompetingRisks.fit(
                [3, 5, 2, 8, 4, 6, 1, 7, 3, 9, 5, 2],
                [1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 1],
                ["a", "b", "a", None, "b", "a"]
                + ["b", None, "a", None, "a", "b"],
                baseline="log",
            )
        ),
        "discrete_time_multistate": lambda: (
            surpyval.DiscreteTimeMultiState.fit(
                **ms_count_data(), baseline="log", clock="reset"
            )
        ),
        "mcf": lambda: NonParametricCounting.fit(
            np.array([5.0, 12.0, 20.0, 8.0, 15.0, 25.0]),
            np.array([1, 1, 1, 2, 2, 2]),
            np.array([0, 0, 1, 0, 0, 1]),
        ),
        "terminal_mcf": lambda: TerminalMCF.fit(
            [5.0, 12.0, 20.0, 8.0, 15.0, 25.0],
            [1, 1, 1, 2, 2, 2],
            [0, 0, 1, 0, 0, 1],
            terminal={1: 1, 2: 0},
        ),
        "ghosh_lin": lambda: GhoshLin.fit(
            [2.0, 5.0, 6.0, 3.0, 8.0, 4.0, 5.0, 3.0, 6.0, 9.0],
            [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
            i=[1, 1, 1, 2, 2, 4, 4, 5, 5, 6],
            c=[0, 0, 1, 0, 1, 0, 1, 0, 1, 1],
            terminal={1: 1, 2: 0, 4: 1, 5: 1, 6: 0},
        ),
        "panel_count_mcf": lambda: PanelCountMCF.fit(
            [2.0, 5.0, 9.0, 3.0, 8.0, 4.0, 6.0, 10.0],
            [1, 0, 2, 1, 2, 0, 2, 1],
            i=[1, 1, 1, 2, 2, 3, 3, 3],
        ),
        "panel_count_regression": lambda: PanelCountRegression.fit(
            [2.0, 5.0, 9.0, 3.0, 8.0, 4.0, 6.0, 10.0, 3.0, 7.0],
            [0, 0, 0, 1, 1, 1, 1, 1, 0, 0],
            [1, 0, 2, 1, 2, 0, 2, 1, 0, 1],
            i=[1, 1, 1, 2, 2, 3, 3, 3, 4, 4],
        ),
        "cause_specific_panel_count_mcf": lambda: (
            surpyval.CauseSpecificPanelCountMCF.fit(
                [2.0, 5.0, 9.0, 3.0, 8.0] * 2,
                [1, 0, 2, 1, 2, 0, 1, 1, 0, 1],
                i=[1, 1, 1, 2, 2] * 2,
                e=["a"] * 5 + ["b"] * 5,
            )
        ),
        "cause_specific_panel_count_regression": lambda: (
            surpyval.CauseSpecificPanelCountRegression.fit(
                [4.0, 9.0, 3.0, 9.0, 5.0, 9.0, 4.0, 9.0] * 2,
                [0, 0, 0, 0, 1, 1, 1, 1] * 2,
                [1, 0, 0, 1, 1, 1, 2, 1, 0, 1, 1, 0, 0, 1, 0, 1],
                i=[1, 1, 2, 2, 3, 3, 4, 4] * 2,
                e=["a"] * 8 + ["b"] * 8,
            )
        ),
        "relative_survival": lambda: surpyval.RelativeSurvival.fit(
            **relative_data()
        ),
        "excess_hazard": lambda: surpyval.ExcessHazard.fit(
            **relative_reg_data()
        ),
        "rate_table": lambda: surpyval.RateTable([0.01, 0.03], ages=[0, 2]),
        "parametric_recurrence": lambda: CrowAMSAA.fit(
            np.array([10.0, 25.0, 45.0, 70.0, 100.0, 135.0, 175.0])
        ),
        "proportional_intensity": lambda: ProportionalIntensityHPP.fit(
            _pi_data()[0],
            _pi_data()[3],
            i=_pi_data()[1],
            c=_pi_data()[2],
        ),
        "recurrent_cox_andersen_gill": lambda: _recurrent_cox(AndersenGill),
        "recurrent_cox_frailty": lambda: _recurrent_cox(
            RecurrentCoxFrailty, theta=0.5
        ),
        "recurrent_cox_pwp_total": lambda: _recurrent_cox(
            PrenticeWilliamsPeterson
        ),
        "recurrent_cox_pwp_gap": lambda: _recurrent_cox(
            PrenticeWilliamsPeterson, time_scale="gap"
        ),
        "recurrent_cox_wei_lin_weissfeld": lambda: _recurrent_cox(
            WeiLinWeissfeld
        ),
        "renewal": lambda: GeneralizedRenewal.from_params(
            [50.0, 2.0], 0.3, kijima="i", dist=Weibull
        ),
        "renewal_regression": lambda: ProportionalIntensityARA.fit(
            _pi_data()[0],
            _pi_data()[3],
            i=_pi_data()[1],
            c=_pi_data()[2],
        ),
        "effort_clock": lambda: surpyval.EffortClock(
            surpyval.GoelOkumoto, ([20.0, 40.0, 60.0], [200.0, 240.0, 160.0])
        ).from_params([9.0, 0.005]),
        "change_point": lambda: surpyval.ChangePoint(
            surpyval.GoelOkumoto, tau=20.0
        ).from_params([9.0, 0.05, 2.0]),
        "jelinski_moranda": lambda: surpyval.JelinskiMoranda.fit(
            np.array([3.0, 8, 12, 20, 25, 33, 41, 47, 58, 70, 81, 99])
        ),
        "littlewood_verrall": lambda: surpyval.LittlewoodVerrall.from_params(
            [3.0, 10.0, 2.0], n=12
        ),
        "degradation": _degradation,
        "induced_failure_distribution": lambda: _degradation().induced_life(
            n_samples=500, random_state=3
        ),
        "wiener_process": lambda: WienerProcess.fit(
            *_process_data(), threshold=20.0
        ),
        "gamma_process": lambda: GammaProcess.fit(
            *_process_data(1, monotone=True), threshold=15.0
        ),
        "destructive": _destructive,
        "copula": _copula_with_km_margin,
        "copula_regression": _copula_regression,
        "bivariate_non_parametric": _dabrowska,
        "bivariate_turnbull": _bivariate_turnbull,
        "survival_tree": _tree,
        "random_survival_forest": _forest,
        "never_occurs": lambda: NeverOccurs,
        "instantly_occurs": lambda: InstantlyOccurs,
        "joint": _joint,
        "bayesian": lambda: Weibull.fit_bayes(
            [2100.0, 3400, 4050, 5000, 5500, 6000],
            c=[0, 0, 0, 1, 1, 1],
            priors={"beta": sp_prior.around(2, between=(1.5, 3))},
        ),
        "bayesian_regression": _bayesian_regression,
        "bayesian_cox": _bayesian_cox,
        "bayesian_result": _bayesian_result,
        "bayesian_recurrence": lambda: CrowAMSAA.fit_bayes(
            np.array([10.0, 25.0, 45.0, 70.0, 100.0, 135.0, 175.0])
        ),
        "bayesian_proportional_intensity": lambda: (
            ProportionalIntensityHPP.fit_bayes(
                _pi_data()[0],
                _pi_data()[3],
                i=_pi_data()[1],
                c=_pi_data()[2],
            )
        ),
        "bayesian_cause_specific": lambda: CauseSpecificNHPP.fit_bayes(
            *_recurrent_marked_data()[:3], e=_recurrent_marked_data()[3]
        ),
        "bayesian_renewal": _bayesian_renewal,
        "bayesian_mixture_cure": _bayesian_mixture_cure,
        "bayesian_zero_inflated": _bayesian_zero_inflated,
        "bayesian_royston_parmar": lambda: (
            surpyval.RoystonParmar.fit_bayes(
                Weibull.random(60, 10.0, 2.0, random_state=1), df=2
            )
        ),
        "bayesian_frailty": _bayesian_frailty,
        "bayesian_degradation": lambda: surpyval.DegradationAnalysis.fit_bayes(
            *_process_data(4), threshold=15.0
        ),
        "bayesian_process": lambda: GammaProcess.fit_bayes(
            *_process_data(1, monotone=True), threshold=15.0
        ),
        "bayesian_competing_risks": lambda: (
            ParametricCompetingRisks.fit_bayes(
                _cr_data()[0], _cr_data()[2], c=_cr_data()[3]
            )
        ),
        "bayesian_multistate": lambda: ParametricMultiState.fit_bayes(
            **{**ms_data(), "dist": surpyval.Exponential}
        ),
        "bayesian_competing_risks_joint": lambda: (
            ParametricCompetingRisks.fit_bayes(
                [[2, 2], [2, 4], [4, 6], [5, 5], [6, 8], [7, 7], [8, 10]],
                ["a", "b", "a", "b", "a", "a", "b"],
                c=[-1, 2, 2, 0, 2, 0, 2],
                dist=surpyval.Exponential,
            )
        ),
        "bayesian_competing_risks_regression": lambda: (
            surpyval.ParametricCompetingRisksRegression.fit_bayes(
                _cr_data()[0],
                _cr_data()[1],
                _cr_data()[2],
                c=_cr_data()[3],
                model=surpyval.ExponentialPH,
            )
        ),
        "bayesian_multistate_regression": lambda: (
            surpyval.multistate.ParametricMultiStateRegression.fit_bayes(
                **{**ms_data(True), "model": surpyval.ExponentialPH}
            )
        ),
        "bayesian_multistate_panel": lambda: (
            ParametricPanelMultiState.fit_bayes(
                **panel_data(),
                dist=surpyval.Exponential,
                priors={"failure_rate": surpyval.prior.between(0.1, 1.0)},
            )
        ),
        "bayesian_multistate_panel_regression": lambda: (
            ParametricPanelMultiStateRegression.fit_bayes(
                **panel_data(True),
                model=surpyval.ExponentialPH,
                priors={
                    "failure_rate": surpyval.prior.between(0.1, 1.0),
                    "z0": surpyval.prior.between(-1.0, 1.0),
                },
            )
        ),
        "bayesian_jelinski_moranda": lambda: (
            surpyval.JelinskiMoranda.fit_bayes(
                [3, 8, 12, 20, 25, 33, 41, 47, 58, 70, 81, 99],
                priors={"N": surpyval.prior.between(12, 40)},
            )
        ),
        "bayesian_littlewood_verrall": lambda: (
            surpyval.LittlewoodVerrall.fit_bayes(
                surpyval.LittlewoodVerrall.from_params(
                    [3.0, 10.0, 2.0]
                ).random(40, random_state=1),
                gaps=True,
                priors={"alpha": surpyval.prior.between(1, 11)},
            )
        ),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return builders[name]()


CASES = [
    "parametric",
    "parametric_truncated",
    "parametric_lfp_zi",
    "parametric_offset",
    "kaplan_meier",
    "kaplan_meier_uncensored",
    "nelson_aalen_truncated",
    "turnbull",
    "parametric_regression",
    "distributional_regression",
    "mixture_cure",
    "promotion_time_cure",
    "equivalence",
    "service ageing",
    "zero_inflated",
    "accelerated_life",
    "cox",
    "cox_delayed_entry",
    "frailty",
    "case_cohort",
    "nested_case_control",
    "cox_frailty",
    "cox_mixed_effects",
    "additive_hazards",
    "aalen_additive",
    "buckley_james",
    "cox_aalen",
    "rank_aft",
    "quantile_regression",
    "proportional_odds",
    "interval_cox",
    "cox_npmle",
    "mixture",
    "royston_parmar",
    "fine_gray",
    "cr_proportional_hazards",
    "parametric_competing_risks",
    "parametric_competing_risks_regression",
    "competing_risks",
    "interval_competing_risks",
    "multistate",
    "multistate_cox",
    "multistate_cox_shared",
    "multistate_parametric",
    "multistate_parametric_regression",
    "landmark_cox",
    "multistate_parametric_reset",
    "multistate_parametric_regression_reset",
    "multistate_panel",
    "multistate_panel_regression",
    "multistate_panel_parametric",
    "multistate_panel_parametric_regression",
    "cause_specific_mcf",
    "cause_specific_nhpp",
    "cause_specific_proportional_intensity",
    "cause_specific_andersen_gill",
    "cause_specific_frailty",
    "joint_frailty",
    "shared_frailty",
    "nested_frailty",
    "discrete_growth",
    "binomial_regression",
    "discrete_time_regression",
    "competing_risks_frailty",
    "discrete_time_causes",
    "discrete_time_multistate",
    "mcf",
    "terminal_mcf",
    "ghosh_lin",
    "panel_count_mcf",
    "panel_count_regression",
    "cause_specific_panel_count_mcf",
    "cause_specific_panel_count_regression",
    "relative_survival",
    "excess_hazard",
    "rate_table",
    "parametric_recurrence",
    "proportional_intensity",
    "recurrent_cox_andersen_gill",
    "recurrent_cox_frailty",
    "recurrent_cox_pwp_total",
    "recurrent_cox_pwp_gap",
    "recurrent_cox_wei_lin_weissfeld",
    "renewal",
    "renewal_regression",
    "effort_clock",
    "change_point",
    "jelinski_moranda",
    "littlewood_verrall",
    "degradation",
    "induced_failure_distribution",
    "wiener_process",
    "gamma_process",
    "destructive",
    "copula",
    "copula_regression",
    "bivariate_turnbull",
    "bivariate_non_parametric",
    "survival_tree",
    "random_survival_forest",
    "never_occurs",
    "instantly_occurs",
    "joint",
    "bayesian",
    "bayesian_regression",
    "bayesian_cox",
    "bayesian_result",
    "bayesian_recurrence",
    "bayesian_proportional_intensity",
    "bayesian_cause_specific",
    "bayesian_renewal",
    "bayesian_mixture_cure",
    "bayesian_zero_inflated",
    "bayesian_royston_parmar",
    "bayesian_frailty",
    "bayesian_degradation",
    "bayesian_process",
    "bayesian_competing_risks",
    "bayesian_multistate",
    "bayesian_competing_risks_joint",
    "bayesian_competing_risks_regression",
    "bayesian_multistate_regression",
    "bayesian_multistate_panel",
    "bayesian_multistate_panel_regression",
    "bayesian_jelinski_moranda",
    "bayesian_littlewood_verrall",
]


def _bayesian_renewal():
    """The Bayesian imperfect-repair fit of two systems (as the
    ``fit_bayes`` example of ``ARA``)."""
    x = np.array([3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60])
    i = np.array([1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2])
    c = np.array([0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
    return surpyval.recurrent.ARA.fit_bayes(x, i, c=c, m=2)


def _bayesian_mixture_cure():
    """The Bayesian mixture-cure fit of 150 units with one binary
    covariate (as the ``fit_bayes`` example of ``MixtureCure``)."""
    rng = np.random.default_rng(3)
    Z = rng.binomial(1, 0.5, size=(150, 1)).astype(float)
    cured = rng.uniform(size=150) < np.where(Z[:, 0] > 0, 0.5, 0.25)
    life = Weibull.random(150, 10.0, 2.0, random_state=4)
    x = np.where(cured, 40.0, np.minimum(life, 40.0))
    c = np.where(cured | (life > 40.0), 1, 0)
    return surpyval.MixtureCure(Weibull).fit_bayes(x, Z, c)


def _bayesian_zero_inflated():
    """The Bayesian zero-inflated Weibull fit of 80 units with one binary
    covariate, failures at time 0 in both groups."""
    Z = np.tile([0.0, 1.0], 40)[:, None]
    x = Weibull.random(80, 10.0, 1.5, random_state=2)
    x[:6] = 0.0
    return surpyval.ZeroInflated(Weibull).fit_bayes(x, Z)


def _bayesian_frailty():
    """The Bayesian gamma-frailty Weibull fit of 20 groups of 4 with one
    binary covariate."""
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(20), 4)
    Z = rng.binomial(1, 0.5, size=(80, 1)).astype(float)
    x = Weibull.random(80, 10.0, 2.0, random_state=3)
    return surpyval.WeibullFrailty.fit_bayes(x, Z=Z, groups=groups)


def _bayesian_result():
    """The shared Bayesian result, from a family's target (here the
    regression's, as ``fit_target``'s example)."""
    from surpyval import WeibullPH
    from surpyval.bayes import fit_target
    from surpyval.bayes.regression import RegressionTarget

    rng = np.random.default_rng(1)
    Z = rng.normal(size=(30, 1))
    x = Weibull.random(30, 50.0, 2.0, random_state=2)
    return fit_target(RegressionTarget(WeibullPH.fit(x, Z)))


def _bayesian_regression():
    """A Bayesian Weibull proportional hazards fit (the Laplace
    engine)."""
    from surpyval import WeibullPH

    rng = np.random.default_rng(1)
    Z = rng.normal(size=(30, 1))
    x = Weibull.random(30, 50.0, 2.0, random_state=2)
    return WeibullPH.fit_bayes(x, Z)


def _bayesian_cox():
    """A Bayesian Cox fit in two strata, with delayed entry and a prior
    on the baseline (a gamma process centred on a Weibull)."""
    rng = np.random.default_rng(1)
    Z = rng.normal(size=(40, 1))
    x = Weibull.random(40, 50.0, 2.0, random_state=2)
    return surpyval.CoxPH.fit_bayes(
        x,
        Z,
        (x > 70).astype(int),
        tl=np.where(np.arange(40) % 4 == 0, 0.5 * x, 0.0),
        strata=np.arange(40) % 2,
        baseline_prior=Weibull.from_params([50.0, 2.0]),
    )


def _frailty_fleet():
    """The ages of six units' 1 to 11 failures, each watched to 60."""
    return np.concatenate(
        [np.r_[60 * (np.arange(n) + 0.5) / n, 60] for n in (1, 1, 2, 3, 8, 11)]
    )


class _LazyModels(dict):
    """Each model is fitted the first time a test asks for it (building
    them all up front cost every xdist worker the full ~15 s)."""

    def __missing__(self, name):
        self[name] = _build(name)
        return self[name]

    def values(self):
        return [self[name] for name in CASES]


_MODELS = _LazyModels()


@pytest.fixture
def models():
    return _MODELS


def _exact_key(value):
    """A key equal for two arguments only if they are: a numeric array
    (or list) by its dtype, shape and bytes, a plain scalar by its
    ``repr``; anything else by a key of its own, so it never matches."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return ("scalar", repr(value))
    try:
        a = np.asarray(value)
    except Exception:
        return ("unmatched", object())
    if a.dtype.kind in "biufc":
        return ("array", a.dtype.str, a.shape, a.tobytes())
    return ("unmatched", object())


_RANKINGS: dict = {}
#: The distributions ranked, but for the case ``parametric``, which ranks all
#: (``_each_ranking_once``).
_A_FEW = ("Exponential", "Weibull", "LogNormal")
_RANKED: "dict[str, tuple | None]" = {"include": _A_FEW}


@pytest.fixture(autouse=True, scope="module")
def _each_ranking_once():
    """``surpyval.fit_best`` computed once per exact set of arguments.

    A univariate model's ``diagnose()`` ranks the other distributions on
    its data with ``fit_best`` (``diagnostics.univariate._alternatives``):
    about 235 fits, over 90% of the call (148 of 154 s on one core for
    the truncated parametric case's eight points). The round-trip tests
    call ``diagnose`` on the original and on each restored copy with data
    (five to nine times a case before), so the ranking of one data set
    was computed again each time. ``fit_best`` is a function of its
    arguments alone (it draws nothing from numpy's global generator), so
    a restored model whose data are the original's, bit for bit, gets
    the ranking the original got, which a fresh call would give too; a
    restored model whose data differ in any bit misses and is ranked
    afresh, and ``_same`` compares the two reports whole (their
    ``to_dict()``), so a lost or altered value shows in ``diagnose``
    too. Each caller gets its own copy.

    Which distributions are ranked says nothing of the model that was
    stored, so one case ranks them all, and the others a few (``_RANKED``),
    each fitted to the case's own data: all of them took most of a minute
    for the truncated case."""
    real = surpyval.fit_best

    def fit_best(*args, **kwargs):
        key = (
            tuple(_exact_key(a) for a in args),
            tuple(sorted((k, _exact_key(v)) for k, v in kwargs.items())),
            _RANKED["include"],
        )
        if key not in _RANKINGS:
            _RANKINGS[key] = real(*args, **{**_RANKED, **kwargs})
        return copy.deepcopy(_RANKINGS[key])

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(surpyval, "fit_best", fit_best)
        yield


class _Refits:
    """The refits of a method that makes hundreds
    (``_refits_by_what_they_are_given``): the first of a call is made, and
    stands for the others, whose arguments are kept."""

    def __init__(self):
        self.given = None
        self.first = None
        self.in_a_method = False
        self.all_made = False

    @contextlib.contextmanager
    def of_a_call(self):
        """Within it, a list of what each refit is given."""
        self.given, self.first = [], None
        try:
            yield self.given
        finally:
            self.given = None

    def by(self, method):
        @functools.wraps(method)
        def called(*args, **kwargs):
            before, self.in_a_method = self.in_a_method, True
            try:
                return method(*args, **kwargs)
            finally:
                self.in_a_method = before

        return called

    def of(self, fit):
        @functools.wraps(fit)
        def refit(*args, **kwargs):
            if self.given is None or not self.in_a_method:
                return fit(*args, **kwargs)
            given = pickle.dumps((args, sorted(kwargs.items())))
            self.given.append(hashlib.sha256(given).hexdigest())
            if self.first is None or self.all_made:
                self.in_a_method = False
                try:
                    self.first = fit(*args, **kwargs)
                finally:
                    self.in_a_method = True
            return copy.copy(self.first)

        return refit


_REFITS = _Refits()


@pytest.fixture(autouse=True, scope="module")
def _refits_by_what_they_are_given():
    """A restored model is asked for its bounds, its coverage check and its
    tests by simulation as the original is, at one seed. That each of their
    refits is the original's too needs no second search, nor a first: the
    samples, the options and the start that each is given say so, bit for
    bit, and ``_call`` gives them with the answer. One refit a call is made,
    but for the case ``parametric``, which makes them all, of each kind
    (``test_json_round_trip_reproduces_every_public_method``).
    (1,000 of the offset Weibull's ``coverage_check`` were made three times
    over, 999 of the renewal regression's ``cramer_von_mises`` twice.)

    The expected counts that a Bayesian renewal model's ``mcf`` averages are
    likewise computed once per exact set of arguments (``once``)."""
    from surpyval.diagnostics import univariate
    from surpyval.recurrent import ProportionalIntensityARA, diagnostics
    from surpyval.recurrent.renewal import _posterior_counts
    from surpyval.univariate import _refit_bounds
    from surpyval.univariate.parametric import _bootstrap, _coverage_check
    from surpyval.univariate.parametric.optimised_fit import OptimisedFitMixin

    makers = (
        (_coverage_check, "_replicate"),
        (_refit_bounds, "bootstrap_draws"),
        (_bootstrap, "bootstrap_draws"),
        (_bootstrap, "kept_jackknife_fits"),
        (diagnostics, "_cvm_pvalue"),
        (univariate, "bootstrap"),
    )
    fits = (
        (OptimisedFitMixin, "fit"),
        (type(surpyval.CoxFrailty), "fit"),
        (ProportionalIntensityARA, "_fit_from_recurrent_data"),
    )
    with pytest.MonkeyPatch.context() as mp:
        for owner, name in makers:
            mp.setattr(owner, name, _REFITS.by(getattr(owner, name)))
        for owner, name in fits:
            mp.setattr(owner, name, _REFITS.of(getattr(owner, name)))
        count_at = _posterior_counts.count_at
        mp.setattr(_posterior_counts, "count_at", once(count_at))
        yield


def _model_class(model):
    """The model's public class: a private route of a public class (the
    interval-censored ``CompetingRisks``) is documented under it."""
    cls = model if isinstance(model, type) else type(model)
    while cls.__name__.startswith("_"):
        cls = cls.__base__
    return cls


def _dicts(model):
    """``to_dict()`` and, where supported, ``to_dict(with_data=True)``."""
    out = {"plain": model.to_dict()}
    if "with_data" in inspect.signature(model.to_dict).parameters:
        out["with_data"] = model.to_dict(with_data=True)
    return out


def _strict_loads(text):
    """``json.loads`` that refuses the non-standard literals, as a strict
    parser (JavaScript's ``JSON.parse``) does."""

    def refuse(literal):
        raise ValueError(f"non-standard JSON literal {literal}")

    return json.loads(text, parse_constant=refuse)


# -- every registered class is covered ---------------------------------------


def test_cases_cover_every_registered_model_class(models):
    registered = set(_TAGGED_MODELS) | {
        c for _, c in _PARAMETERIZATIONS.values()
    }
    covered = {_model_class(m).__name__ for m in models.values()}
    # "InstantlyOccurs"/"NeverOccurs" are classes that are the model.
    covered |= {m.__name__ for m in models.values() if isinstance(m, type)}
    assert registered <= covered, registered - covered


# -- the documented layout of the saved-model dictionary ---------------------

_SERIALISATION_PAGE = (
    Path(surpyval.__file__).resolve().parent.parent
    / "docs"
    / "surpyval.serialisation.rst"
)


def _documented_tables():
    """The key tables of "The saved-model dictionary" on the
    serialisation page: the keys any model writes when they apply, and
    each class's identifying key, keys always written and keys written
    when they apply."""
    if not _SERIALISATION_PAGE.exists():
        pytest.skip("the docs are not next to the package")
    text = _SERIALISATION_PAGE.read_text(encoding="utf-8")
    section = text.split("The saved-model dictionary\n", 1)[1]
    optional_table = section.split("Keys any model writes when they apply")[
        1
    ].split("Names shared between families")[0]
    optional = set(re.findall(r"^   \* - ``(\w+)``", optional_table, re.M))
    per_class = section.split("Keys of each class")[1]
    rows = re.findall(
        r"^   \* - ``(\w+)``\n     - (.*)\n     - (.*)\n     - (.*)$",
        per_class,
        re.M,
    )

    def names(cell):
        return set(re.findall(r"``(\w+)``", cell))

    classes = {
        cls: (ident, names(always), names(when))
        for cls, ident, always, when in rows
    }
    return optional, classes


@pytest.mark.parametrize("name", CASES)
def test_every_dict_has_the_documented_common_keys(name, models):
    # The keys the docs promise on every dictionary: the schema number
    # and the key the package-level reader dispatches on.
    model = models[name]
    d = model.to_dict()
    assert isinstance(d["schema"], int)
    cls = _model_class(model).__name__
    if d.get("model") in _TAGGED_MODELS:
        assert d["model"] == cls
    else:
        assert _PARAMETERIZATIONS[d["parameterization"]][1] == cls


@pytest.mark.parametrize("name", CASES)
def test_to_dict_keys_match_the_serialisation_page(name, models):
    optional, classes = _documented_tables()
    model = models[name]
    cls = _model_class(model).__name__
    assert cls in classes, f"{cls} has no row on the serialisation page"
    ident, always, when = classes[cls]
    d = model.to_dict()
    if d.get("model") == cls:
        assert ident == f'``"model": "{cls}"``'
    else:
        assert ident == (f'``"parameterization": "{d["parameterization"]}"``')
    keys = set(d) - {"schema", "model", "parameterization"}
    missing = always - keys
    assert not missing, f"{cls}: documented as always written: {missing}"
    undocumented = keys - always - when - optional
    assert not undocumented, f"{cls}: not on the page: {undocumented}"


def test_serialisation_page_lists_only_registered_classes():
    _, classes = _documented_tables()
    registered = set(_TAGGED_MODELS) | {
        c for _, c in _PARAMETERIZATIONS.values()
    }
    assert set(classes) == registered


# -- (a) strict JSON ----------------------------------------------------------


@pytest.mark.parametrize("name", CASES)
def test_every_dict_is_strict_json(name, models):
    for kind, d in _dicts(models[name]).items():
        # used to raise "Out of range float values are not JSON compliant"
        text = json.dumps(d, allow_nan=False)
        _strict_loads(text)
        assert d["schema"] == required_schema(d)


def test_non_finite_values_are_null_with_a_record(models):
    d = models["kaplan_meier_uncensored"].to_dict()
    assert d["H"][-1] is None and d["greenwood"][-1] is None
    last = len(d["H"]) - 1
    assert d[NON_FINITE_KEY] == {
        "inf": [f"/H/{last}"],
        "nan": [f"/greenwood/{last}"],
    }
    d = models["parametric"].to_dict(with_data=True)
    assert d["data"]["t"][0] == [None, None]
    assert "/data/t/0/0" in d[NON_FINITE_KEY]["-inf"]
    assert "/data/t/0/1" in d[NON_FINITE_KEY]["inf"]
    # no non-finite value, no record
    assert NON_FINITE_KEY not in models["parametric"].to_dict()


def test_restored_values_are_the_original_non_finite_ones(models):
    km = models["kaplan_meier_uncensored"]
    r = surpyval.from_dict(
        json.loads(json.dumps(km.to_dict(), allow_nan=False))
    )
    assert np.isposinf(r.H[-1]) and np.isnan(r.greenwood[-1])
    np.testing.assert_array_equal(r.H, km.H)

    wb = models["parametric_truncated"]
    d = json.loads(json.dumps(wb.to_dict(with_data=True), allow_nan=False))
    r = Parametric.from_dict(d)
    np.testing.assert_array_equal(r.data["t"], wb.data["t"])
    assert np.isposinf(r.data["t"][:, 1]).all()

    cox = models["cox_delayed_entry"]
    d = json.loads(json.dumps(cox.to_dict(), allow_nan=False))
    r = surpyval.from_dict(d)
    np.testing.assert_array_equal(r.tl, cox.tl)
    assert np.isneginf(r.tl).any()


# -- the full round trip: every public method ---------------------------------

# Methods not compared: constructors and writers, plots, anything random,
# and the mixture's EM steps (which refit the model in place).
_SKIP_PREFIXES = (
    "fit",
    "from_",
    "to_",
    "plot",
    "random",
    "simulate",
    "sample",
    "bootstrap",
)
_SKIP = {
    "EM",
    "expectation",
    "maximisation",
    "initialise_params",
}
_T = np.array([2.0, 6.0, 9.0])
_Z = np.array([[0.5, -0.2], [0.1, 0.3], [1.0, 0.0]])


def _candidate_args(model):
    out = [
        (),
        (_T,),
        (_T, _Z),
        (_T, np.full((3, 1), 2.5)),
        (_T, _Z[0]),
        (np.array([0.1, 0.5, 0.9]),),
        (6.0,),
    ]
    for attr in ("event_types", "causes"):
        for label in list(getattr(model, attr, None) or [])[:2]:
            out += [(_T, label), (_T, _Z[0], label)]
    return out


def _same(a, b):
    if isinstance(a, (list, tuple)):
        return (
            isinstance(b, (list, tuple))
            and len(a) == len(b)
            and all(_same(x, y) for x, y in zip(a, b))
        )
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if hasattr(a, "columns") and hasattr(a, "to_numpy"):
        return list(a.columns) == list(b.columns) and _same(
            a.to_numpy(), b.to_numpy()
        )
    if isinstance(a, (str, bool, type(None))):
        return a == b
    if isinstance(a, (np.ndarray, np.generic, int, float)):
        a, b = np.asarray(a), np.asarray(b)
        if a.dtype.kind in "biufc" and b.dtype.kind in "biufc":
            return a.shape == b.shape and np.allclose(
                a, b, rtol=1e-9, atol=0, equal_nan=True
            )
        return a.shape == b.shape and all(
            _same(x, y) for x, y in zip(a.ravel(), b.ravel())
        )
    if type(a).__name__ == "Diagnosis" and type(b) is type(a):
        # diagnose(): the whole report (its rows, advice and notes), not
        # only that one came back
        return _same(a.to_dict(), b.to_dict())
    record = dataclasses.is_dataclass(a) and type(b) is type(a)
    if record and type(a).__name__ != "MaximumCheck":
        # a result record: every field, but how long it took. (A maximum
        # check says of a model saved without its data that it cannot tell
        # all that it could with them.)
        fields = [f.name for f in dataclasses.fields(a) if f.name != "seconds"]
        return all(_same(getattr(a, k), getattr(b, k)) for k in fields)
    # other objects (fitted sub-models, other result records): same type
    return type(a) is type(b)


def _public_methods(model):
    """The public methods the model's class defines (not callables held
    as instance attributes, such as a life model's ``fun``)."""
    cls = _model_class(model)
    for name in sorted(dir(cls)):
        if name.startswith("_") or name.startswith(_SKIP_PREFIXES):
            continue
        if name in _SKIP or not callable(getattr(cls, name, None)):
            continue
        if isinstance(getattr(cls, name), type):
            continue
        yield name, getattr(model, name)


def _call(method, args):
    """The method's answer, and what each of its refits was given
    (``_Refits``)."""
    # (a fifth of the default refits: both models' bounds are compared to
    # rounding, however few they rest on)
    n_boot = inspect.signature(method).parameters.get("n_boot")
    fewer = n_boot is not None and n_boot.default == 1000
    np.random.seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with _REFITS.of_a_call() as given:
            answer = method(*args, **({"n_boot": 200} if fewer else {}))
    return answer, given


def _compare_every_method(model, restored, expected=None, strict=False):
    """Compare each public method of ``restored`` with ``model``'s, on the
    first candidate arguments the original takes; the number compared.

    ``expected``, a dict, keeps the original's answers between the
    restored copies one test compares (the plain and the with-data dict,
    or the two readers), so each is computed once: the calls are seeded
    and the same either way. With ``strict``, nothing may raise on the
    restored model; otherwise a ``ValueError`` that says the method needs
    the data is the documented answer."""
    if expected is None:
        expected = {}
    compared = 0
    for name, method in _public_methods(model):
        for i, args in enumerate(_candidate_args(model)):
            if (name, i) not in expected:
                try:
                    expected[name, i] = (True, _call(method, args))
                except Exception:
                    expected[name, i] = (False, None)
            ok, value = expected[name, i]
            if not ok:
                continue
            if strict:
                got = _call(getattr(restored, name), args)
            else:
                try:
                    got = _call(getattr(restored, name), args)
                except ValueError as err:
                    # The documented exception: what needs the fitted data
                    # (plot data, residuals, likelihood inference) says so.
                    assert "data" in str(err), (name, err)
                    break
            assert _same(value, got), name
            compared += 1
            break
    return compared


# The models whose dictionary with their data must give back every method:
# nothing may raise on the restored copy.
_EVERY_METHOD_WITH_DATA = (
    "parametric",
    "parametric_truncated",
    "kaplan_meier",
)


@pytest.mark.parametrize("name", CASES)
def test_json_round_trip_reproduces_every_public_method(
    name, models, monkeypatch
):
    in_full = name == "parametric"
    if in_full:
        # The case whose refits are all made, and whose ranking is of every
        # distribution: a coverage check and a goodness-of-fit test by
        # simulation among its methods, and the bootstrap's bounds below
        monkeypatch.setitem(_RANKED, "include", None)
        monkeypatch.setattr(_REFITS, "all_made", True)
        # (one by one, so that they can be counted: a Weibull's are worked
        # out together, which ``test_bootstrap_together`` holds to these)
        from surpyval.univariate.parametric import _bootstrap

        monkeypatch.setattr(_bootstrap, "_solved_together", lambda *_: None)
    model = models[name]
    expected = {}
    if name in _EVERY_METHOD_WITH_DATA:
        # the strict check below needs the with-data dict to exist
        assert "with_data" in _dicts(model)
    for kind, d in _dicts(model).items():
        text = json.dumps(d, allow_nan=False)
        restored = surpyval.from_dict(_strict_loads(text))
        assert _model_class(restored) is _model_class(model)
        # the class's own reader gives the same model
        again = _model_class(model).from_dict(_strict_loads(text))
        assert _model_class(again) is _model_class(model)
        if isinstance(model, type):
            assert restored is model and again is model
            continue
        assert json.dumps(again.to_dict()) == json.dumps(restored.to_dict())
        # With the data stored, nothing may raise on the restored model of
        # the parametric models and the Kaplan-Meier. (This was a test of
        # its own, which computed every method of these three again,
        # ``diagnose`` included, on another xdist worker.)
        strict = kind == "with_data" and name in _EVERY_METHOD_WITH_DATA
        assert _compare_every_method(model, restored, expected, strict) > 0
        if in_full and strict:
            for seed, method in enumerate(("bootstrap", "bca")):
                # (a seed each: a model keeps the refits of one it has drawn)
                kwargs = dict(method=method, n_boot=200, random_state=seed)
                got, want = (
                    _call(functools.partial(m.cb, _T, **kwargs), ())
                    for m in (restored, model)
                )
                assert len(want[1]) >= 200, method
                assert _same(want, got), method


# -- old dictionaries (NaN/Infinity literals) still load ----------------------


def _legacy_text(d, schema=1):
    """What SurPyval wrote before: the non-finite floats themselves, as
    json's NaN/Infinity literals, under schema 1."""
    old = decode_non_finite(d)
    old["schema"] = schema
    return json.dumps(old)


@pytest.mark.parametrize(
    "name",
    [
        "kaplan_meier_uncensored",
        "parametric_truncated",
        "cox_delayed_entry",
        "copula",
    ],
)
def test_legacy_dicts_with_nan_and_infinity_still_load(name, models):
    model = models[name]
    d = _dicts(model).get("with_data", model.to_dict())
    text = _legacy_text(d)
    assert "Infinity" in text or "NaN" in text
    expected = {}
    restored = surpyval.from_dict(json.loads(text))
    _compare_every_method(model, restored, expected)
    restored = _model_class(model).from_dict(json.loads(text))
    _compare_every_method(model, restored, expected)


def test_legacy_file_loads(tmp_path):
    km = KaplanMeier.fit(X0)
    fp = tmp_path / "old_km.json"
    fp.write_text(_legacy_text(km.to_dict(), schema=0))
    assert "Infinity" in fp.read_text()
    restored = surpyval.from_json(fp)
    assert np.isposinf(restored.H[-1])
    np.testing.assert_allclose(restored.sf(_T), km.sf(_T))
    assert np.isposinf(NonParametric.from_json(fp).H[-1])


def test_legacy_cox_null_entry_times_still_read_as_minus_inf(models):
    # Schema-1 Cox dicts wrote a missing entry time as a bare null.
    cox = models["cox_delayed_entry"]
    d = decode_non_finite(cox.to_dict())
    d["tl"] = [None if np.isneginf(v) else v for v in d["tl"]]
    d["schema"] = 1
    restored = surpyval.from_dict(json.loads(json.dumps(d, allow_nan=False)))
    np.testing.assert_array_equal(restored.tl, cox.tl)


# -- (b) to_json(with_data=True) ---------------------------------------------


@pytest.mark.parametrize("name", ["parametric_truncated", "kaplan_meier"])
def test_to_json_with_data(name, models, tmp_path):
    model = models[name]
    fp = tmp_path / "model.json"
    model.to_json(fp, with_data=True)
    on_disk = _strict_loads(fp.read_text())
    assert on_disk == json.loads(
        json.dumps(model.to_dict(with_data=True), allow_nan=False)
    )
    assert "data" in on_disk
    restored = surpyval.from_json(fp)
    if name == "kaplan_meier":
        expected = model.cb(_T, method="bootstrap", n_boot=20, random_state=1)
        got = restored.cb(_T, method="bootstrap", n_boot=20, random_state=1)
        np.testing.assert_allclose(expected, got)
    else:
        assert restored.bic() == pytest.approx(model.bic())
        np.testing.assert_array_equal(restored.data["t"], model.data["t"])

    model.to_json(fp)
    assert "data" not in _strict_loads(fp.read_text())


def test_to_json_with_data_refused_where_to_dict_has_no_data(models, tmp_path):
    with pytest.raises(TypeError, match="does not store the fitted data"):
        models["cox"].to_json(tmp_path / "cox.json", with_data=True)


@pytest.mark.parametrize("name", CASES)
def test_to_json_writes_strict_json(name, models, tmp_path):
    model = models[name]
    fp = tmp_path / "model.json"
    model.to_json(fp)
    _strict_loads(fp.read_text())
    restored = surpyval.from_json(fp)
    assert _model_class(restored) is _model_class(model)


# -- (c) class readers apply the shared checks --------------------------------


@pytest.mark.parametrize(
    "name", [n for n in CASES if n not in ("never_occurs", "instantly_occurs")]
)
def test_class_from_dict_names_a_missing_entry(name, models):
    model = models[name]
    reader = _model_class(model)
    full = json.loads(json.dumps(model.to_dict(), allow_nan=False))
    named = 0
    for key in full:
        d = {k: v for k, v in full.items() if k != key}
        try:
            reader.from_dict(d)
        except ValueError as err:
            # a missing entry used to escape as a bare KeyError
            if f"no {key!r} entry, which {reader.__name__}" in str(err):
                named += 1
                # (without its dispatch key the package reader cannot
                # tell which class to use, and says that instead)
                if key not in ("parameterization", "model"):
                    with pytest.raises(ValueError, match=f"no '{key}' entry"):
                        surpyval.from_dict(d)
    # Any other exception than ValueError fails the test above; and at
    # least one entry is reported by name.
    assert named > 0


@pytest.mark.parametrize("name", CASES)
def test_class_from_dict_refuses_a_newer_or_bad_schema(name, models):
    model = models[name]
    reader = _model_class(model)
    d = model.to_dict()
    for bad, message in ((99, "schema version 99"), ("2", "integer")):
        d["schema"] = bad
        with pytest.raises(ValueError, match=message):
            reader.from_dict(d)


@pytest.mark.parametrize("name", ["parametric", "kaplan_meier", "cox"])
def test_class_from_dict_refuses_a_non_dict(name, models):
    with pytest.raises(ValueError, match="dict"):
        _model_class(models[name]).from_dict(["not", "a", "dict"])


def test_parametric_from_dict_checks_parameter_bounds(models):
    d = models["parametric"].to_dict()
    d["params"] = [-1.0, 2.0]
    # Parametric.from_dict used to restore a negative Weibull scale
    with pytest.raises(ValueError, match="outside its bounds"):
        Parametric.from_dict(d)
    d = models["parametric_lfp_zi"].to_dict()
    d["p"] = 1.5
    with pytest.raises(ValueError, match="proportion"):
        Parametric.from_dict(d)


@pytest.mark.parametrize(
    "record, message",
    [
        ({"inf": ["/H/0"]}, "not null"),
        ({"inf": ["/nothing"]}, "does not exist"),
        ({"huge": ["/H/0"]}, "unknown kind"),
        ({"inf": "/H/0"}, "not a list"),
        ({"inf": ["H/0"]}, "not a JSON Pointer"),
    ],
)
def test_corrupt_non_finite_record_is_refused(record, message, models):
    d = models["kaplan_meier"].to_dict()
    d[NON_FINITE_KEY] = record
    with pytest.raises(ValueError, match=message):
        NonParametric.from_dict(d)


def test_degenerate_class_readers_check_the_schema():
    for cls in (NeverOccurs, InstantlyOccurs):
        d = cls.to_dict()
        d["schema"] = 99
        with pytest.raises(ValueError, match="schema version 99"):
            cls.from_dict(d)


# -- the encoding itself ------------------------------------------------------


def test_encode_decode_round_trip_and_pointer_escaping():
    original = {
        "a/b": [1.0, np.inf],
        "c~d": {"e": (np.float64(-np.inf), 2)},
        "arr": np.array([[np.nan, 1.0]]),
        "none": None,
        "n": np.int64(3),
    }
    d = encode_non_finite(dict(original))
    json.dumps(d, allow_nan=False)
    assert d[NON_FINITE_KEY] == {
        "inf": ["/a~1b/1"],
        "-inf": ["/c~0d/e/0"],
        "nan": ["/arr/0/0"],
    }
    assert type(d["n"]) is int and d["none"] is None
    back = decode_non_finite(json.loads(json.dumps(d)))
    assert back["a/b"] == [1.0, np.inf]
    assert back["c~d"]["e"] == [-np.inf, 2]
    assert np.isnan(back["arr"][0][0])
    # an unrecorded null stays None
    assert back["none"] is None
    assert NON_FINITE_KEY not in back


def test_decode_leaves_input_untouched_and_is_idempotent():
    d = encode_non_finite({"x": [np.inf]})
    frozen = json.dumps(d)
    once = decode_non_finite(d)
    assert json.dumps(d) == frozen
    assert decode_non_finite(once) == once == {"x": [np.inf]}
    plain = {"x": [1.0]}
    assert decode_non_finite(plain) is plain


def test_surpyval_data_to_json_is_strict_and_round_trips(tmp_path):
    data = SurpyvalData(x=[1.0, 2.0, 3.0], c=[0, 1, 0], tl=[0.5, -np.inf, 0])
    text = data.to_json()
    parsed = _strict_loads(text)
    assert parsed[NON_FINITE_KEY] == {
        "inf": ["/t/0/1", "/t/1/1", "/t/2/1"],
        "-inf": ["/t/1/0"],
    }
    restored = SurpyvalData.from_json(text)
    np.testing.assert_array_equal(restored.t, data.t)
    # files written before still load
    legacy = json.dumps(decode_non_finite(parsed))
    assert "Infinity" in legacy
    np.testing.assert_array_equal(SurpyvalData.from_json(legacy).t, data.t)
    fp = tmp_path / "data.json"
    data.to_json(fp)
    _strict_loads(fp.read_text())
    np.testing.assert_array_equal(SurpyvalData.from_json(fp).t, data.t)


def test_secondary_clock_to_json_is_strict_and_round_trips(tmp_path):
    # The two-clock fits' second clock (0.29): its readings (windows
    # too), its entry readings and its name.
    clock = surpyval.SecondaryClock(
        [[1.0, 3.0], [5.0, 5.0]], tl=[0.0, 0.5], name="landings"
    )
    parsed = _strict_loads(clock.to_json())
    assert parsed["class"] == "SecondaryClock"
    for restored in (
        surpyval.from_json(clock.to_json()),
        surpyval.from_dict(parsed),
    ):
        assert isinstance(restored, surpyval.SecondaryClock)
        np.testing.assert_array_equal(restored.values, clock.values)
        np.testing.assert_array_equal(restored.tl, clock.tl)
        assert restored.name == "landings"
    fp = tmp_path / "clock.json"
    clock.to_json(fp)
    _strict_loads(fp.read_text())
    assert surpyval.SecondaryClock.from_json(fp).name == "landings"


def test_hand_edited_dicts_name_the_bad_entry():
    # #663: strings of numbers are read as numbers; a word or a ragged
    # covariance is named, not a numpy error later.
    model = Weibull.fit([1.0, 2.0, 3.0, 5.0, 8.0, 13.0])
    d = model.to_dict()
    d["params"] = [str(v) for v in d["params"]]
    restored = surpyval.from_dict(d)
    np.testing.assert_allclose(restored.params, model.params)
    assert restored.sf(4.0) == pytest.approx(model.sf(4.0))
    d = model.to_dict()
    d["params"] = ["ten", 2.0]
    with pytest.raises(ValueError, match="'params' must be numbers"):
        surpyval.from_dict(d)
    d = model.to_dict()
    d["covariance"] = [[1.0, 0.1], [0.1]]
    with pytest.raises(ValueError, match="'covariance' must be a square"):
        surpyval.from_dict(d)


def test_model_functions_read_strings_of_numbers():
    model = Weibull.from_params([10.0, 2.0])
    assert model.sf("10") == model.sf(10.0)
    np.testing.assert_array_equal(model.ff(["5", "10"]), model.ff([5.0, 10.0]))
    with pytest.raises(ValueError, match="'x' must be numbers"):
        model.sf("ten")


# -- what a restored model has beside its predictions -----------------------


def _saved_by_034(name):
    """A model's dictionary written by SurPyval 0.34 from PyPI, with a
    prediction that version made: ``(dict, method, arguments, value)``."""
    page = Path(__file__).parent / "reference" / "data" / "saved_by_0_34.json"
    saved = json.loads(page.read_text(encoding="utf-8"))
    assert saved["surpyval_version"] == "0.34"
    entry = saved["models"][name]
    return entry["dict"], entry["call"], entry["args"], entry["value"]


@pytest.mark.parametrize(
    "name, attribute, expected",
    [
        # what 0.34 did not write stays as 0.34 read it
        ("frailty", "group_labels", [str(j) for j in range(8)]),
        ("cox_frailty", "group_labels", [str(j) for j in range(8)]),
        ("zero_inflated", "fit_route", None),
        ("offset", "bounds", ((None, None), (0, None), (0, None))),
        # and what follows from the rest is there
        ("uniform", "hess_inv", None),
        ("uniform", "a", 1.0),
        ("accelerated_life", "center", [0.0]),
        ("hpp", "name", "Homogeneous Poisson Process"),
        ("hpp", "bounds", ((0, None),)),
        ("hpp", "support", (-np.inf, np.inf)),
        ("proportional_intensity", "name", "Homogeneous Poisson Process"),
        ("bayesian_hpp", "log_evidence", np.nan),
    ],
)
def test_a_file_saved_by_034_loads(name, attribute, expected):
    d, call, args, value = _saved_by_034(name)
    model = surpyval.from_dict(d)
    got = np.asarray(getattr(model, call)(*args), dtype=float).ravel()[0]
    assert got == pytest.approx(value, rel=1e-12)
    np.testing.assert_equal(getattr(model, attribute), expected)
    # and is saved again as it was, or with what it has gained
    again = surpyval.from_dict(json.loads(model.to_json()))
    np.testing.assert_equal(getattr(again, attribute), expected)


@pytest.mark.parametrize("how", ["MLE", "MPP"])
def test_a_restored_parametric_names_its_parameters(how):
    model = Weibull.fit([1.0, 2.0, 3.0, 4.0, 6.0], how=how)
    restored = surpyval.from_dict(model.to_dict())
    assert (restored.alpha, restored.beta) == (model.alpha, model.beta)


def test_a_restored_offset_keeps_the_bound_its_data_set():
    x = [22.0, 25.0, 27.0, 28.0, 30.0, 31.0, 34.0, 38.0]
    model = Weibull.fit(x, offset=True)
    assert model.bounds[0] == (None, 22.0)
    restored = surpyval.from_dict(json.loads(model.to_json()))
    assert restored.bounds == model.bounds
    assert surpyval.from_dict(restored.to_dict()).bounds == model.bounds
    # a model from parameters has no data to set one
    given = Weibull.from_params([10.0, 2.0], gamma=20.0)
    assert "offset_bound" not in given.to_dict()


@pytest.mark.parametrize(
    "labels, expected",
    [
        ([3, 1, 2], [1, 2, 3]),
        ([0.5, 1.5, 2.5], [0.5, 1.5, 2.5]),
        (["b", "a", "c"], ["a", "b", "c"]),
        (["1", "2", "3"], ["1", "2", "3"]),
        # (its text is not its value's as a Python float)
        ([np.float32(0.1), np.float32(0.2), np.float32(0.3)], None),
    ],
)
@pytest.mark.parametrize("fitter", [WeibullFrailty, surpyval.CoxFrailty])
def test_frailty_group_labels_keep_their_type(fitter, labels, expected):
    rng = np.random.default_rng(0)
    groups = [label for label in labels for _ in range(12)]
    x = rng.weibull(2, 36) * 10
    model = fitter.fit(x, rng.normal(size=(36, 1)), groups=groups)
    restored = surpyval.from_dict(json.loads(model.to_json()))
    if expected is not None:
        assert restored.group_labels == expected
        assert [type(v) for v in restored.group_labels] == [
            type(v) for v in expected
        ]
    for label in restored.group_labels:
        assert restored.sf(5.0, [0.0], group=label) == model.sf(
            5.0, [0.0], group=label
        )


def _causes_fitted_together():
    return surpyval.ParametricCompetingRisks.fit_bayes(
        [12, 25, 31, 40, 44, 52, 60, 71, 80, 80],
        [1, 2, 1, 1, 2, 1, 2, None, None, None],
        c=[0, -1, 0, 0, 0, 0, 0, -1, 1, 1],
        dist=surpyval.Exponential,
        tl=[0, 0, 0, 10, 0, 0, 0, 0, 0, 0],
    )


def test_causes_fitted_together_keep_their_joint_fit():
    model = _causes_fitted_together()
    d = json.loads(model.to_json())
    restored = surpyval.from_dict(d)
    fit, back = model.result, restored.result
    np.testing.assert_equal(back.diagnostics, fit.diagnostics)
    assert back.priors.to_dict() == fit.priors.to_dict()
    assert back.default_priors == fit.default_priors
    assert back.summary() == fit.summary()
    assert back.waic().elpd == fit.waic().elpd
    assert back.loo().elpd == fit.loo().elpd
    np.testing.assert_array_equal(back.mle.params, fit.mle.params)
    np.testing.assert_array_equal(restored.mle.params, model.mle.params)
    assert surpyval.from_dict(restored.to_dict()).to_dict() == d

    # A file saved by 0.34 has all of it but the joint fit's entry
    d = surpyval.serialisation.decode_non_finite(d)
    del d["joint"]["fit"]
    old = surpyval.from_dict(d)
    assert old.result is None and old.mle is None
    assert old.sf(30.0) == model.sf(30.0)
    assert "fit" not in old.to_dict()["joint"]


def test_an_undefined_log_evidence_is_read_back_as_nan():
    model = surpyval.HPP.fit_bayes([3.0, 8.0, 20.0, 31.0])
    assert np.isnan(model.log_evidence)
    restored = surpyval.from_dict(json.loads(model.to_json()))
    assert np.isnan(restored.log_evidence)
