"""A regression that takes a baseline distribution refuses a discrete one, or
fits it as one: its ``df`` then sums to 1 over the counts (#2236).

The PH, PO, AH and shared frailty regressions fitted the likelihood of a
continuous life to counts, with no warning. PH and PO now fit the counts.
The factories are found by their signature, so a new one is asked too.
"""

import inspect
import re
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests._helpers import quietly
from surpyval.univariate.parametric.parametric_fitter import ParametricFitter
from surpyval.utils.no_maximum import PASSED_CHECKS

with warnings.catch_warnings():
    # (the deprecated names)
    warnings.simplefilter("ignore", FutureWarning)
    PUBLIC = {name: getattr(sp, name) for name in sp.__all__}

DISCRETE = {
    name: made
    for name, made in PUBLIC.items()
    if isinstance(made, ParametricFitter) and made.discrete
}
DISCRETE["Discretize(Gamma)"] = sp.Discretize(sp.Gamma)

#: What a factory asks for past the distribution
MORE = {
    "AcceleratedLife": (sp.life_models.Power,),
    "JointPH": (sp.degradation.PATH_MODELS["linear"],),
    "JointAFT": (sp.degradation.PATH_MODELS["linear"],),
}
#: Factories of another kind: a distribution of the counts, no regression
OTHERS = {"Discretize"}


def _factories():
    """The public factories whose first argument is a distribution."""
    out = {}
    for name, made in PUBLIC.items():
        if not inspect.isfunction(made) or name in OTHERS:
            continue
        first = next(iter(inspect.signature(made).parameters), None)
        if first in ("distribution", "latency", "dist", "baseline", "F0"):
            out[name] = made
    return out


FACTORIES = _factories()


def test_the_factories_are_found():
    assert {
        "Equivalence",
        "ServiceAgeing",
        "PH",
        "PO",
        "AH",
        "AFT",
        "AcceleratedLife",
        "Frailty",
        "Distributional",
        "MixtureCure",
        "PromotionTimeCure",
        "ZeroInflated",
        "JointPH",
        "JointAFT",
    } <= set(FACTORIES)
    assert {"Geometric", "DiscreteWeibull", "Poisson"} <= set(DISCRETE)


@pytest.mark.parametrize("dist", DISCRETE)
@pytest.mark.parametrize("factory", FACTORIES)
def test_a_discrete_baseline_is_refused_or_sums_to_1(factory, dist):
    more = MORE.get(factory, ())
    try:
        fitter = FACTORIES[factory](DISCRETE[dist], *more)
    except ValueError as error:
        # (each names the distribution it refuses)
        assert dist in str(error)
        # and sends no one to a regression that refuses it too
        assert f"AFT({dist})" not in str(error)
        return
    rng = np.random.default_rng(1)
    Z = rng.integers(0, 2, (80, 1)).astype(float)
    x = np.ceil(4 * rng.weibull(1.3, 80))
    model = quietly(fitter.fit, x, Z)
    total = np.sum(model.df(np.arange(0.0, 5000.0), Z=np.array([1.0])))
    assert total == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("factory", ["PH", "PO"])
@pytest.mark.parametrize("dist", DISCRETE)
def test_ph_and_po_take_every_life_on_the_counts(factory, dist):
    if dist in ("Bernoulli", "Binomial", "FixedEventProbability"):
        with pytest.raises(ValueError, match="not the distribution of a life"):
            FACTORIES[factory](DISCRETE[dist])
    else:
        assert FACTORIES[factory](DISCRETE[dist])._takes_discrete_baseline


@pytest.mark.parametrize("factory", ["AH", "AFT"])
def test_the_refusal_names_a_fit_that_gives_the_model(factory):
    make = FACTORIES[factory]
    with pytest.raises(ValueError, match="DiscreteTimeRegression") as said:
        make(sp.DiscreteWeibull)
    assert f"{factory}(Weibull), for the same model," in str(said.value)
    # and that fit is the maximum of the counts' own likelihood
    rng = np.random.default_rng(3)
    Z = rng.integers(0, 2, (200, 1)).astype(float)
    x = np.ceil(4 * rng.weibull(1.3, 200) * np.exp(-0.4 * Z[:, 0]))
    c = (x > 7).astype(int)
    x = np.minimum(x, 7.0)
    rows = np.column_stack([np.where(c == 0, x - 1, x), x])
    model = quietly(make(sp.Weibull).fit, rows, Z, np.where(c == 0, 2, 1))
    assert model.maximum in PASSED_CHECKS

    def neg_ll(params):
        S = [make(sp.Weibull).sf(t, Z, *params) for t in (x - 1, x)]
        return -np.sum(np.log(np.where(c == 0, S[0] - S[1], S[1])))

    best = neg_ll(model.params)
    assert best == pytest.approx(model.neg_ll(), rel=1e-9)
    for k in range(3):
        for step in (-0.02, 0.02):
            moved = model.params.copy()
            moved[k] += step
            assert neg_ll(moved) > best


def test_the_refusal_of_a_frailty_names_no_intervals():
    with pytest.raises(ValueError, match="has no frailty") as said:
        sp.Frailty(sp.Geometric)
    assert "Frailty(Exponential) on the counts" in str(said.value)
    assert "interval" not in str(said.value)


@pytest.mark.parametrize("factory", ["AH", "Frailty"])
def test_the_refusal_says_to_count_from_1(factory):
    # A Poisson count can be 0, which neither fit it names takes
    with pytest.raises(ValueError, match="add 1 to each count"):
        FACTORIES[factory](sp.Poisson)
    with pytest.raises(ValueError) as said:
        FACTORIES[factory](sp.Geometric)
    assert "add 1" not in str(said.value)
    x, Z = np.array([0.0, 1, 2, 1, 3, 0, 2, 5]), np.eye(2)[[0, 1] * 4][:, :1]
    with pytest.raises(ValueError):
        sp.DiscreteTimeRegression.fit(x, Z)
    quietly(sp.DiscreteTimeRegression.fit, x + 1, Z)
    rows = np.column_stack([x, x + 1])
    quietly(sp.PH(sp.Weibull).fit, rows, Z, np.full(8, 2))


@pytest.mark.parametrize("fitter", ["WeibullPH", "WeibullFrailty"])
def test_a_saved_fit_on_a_discrete_baseline_is_refused(fitter):
    # (one that SurPyval 0.34 fitted)
    rng = np.random.default_rng(1)
    Z = rng.integers(0, 2, (60, 1)).astype(float)
    groups = {"groups": np.arange(60) % 6} if "Frailty" in fitter else {}
    model = quietly(getattr(sp, fitter).fit, rng.weibull(2, 60), Z, **groups)
    saved = model.to_dict()
    assert saved["distribution"] == "Weibull"
    sp.from_dict(saved)
    saved["distribution"] = "DiscreteWeibull"
    with pytest.raises(ValueError, match=re.escape("0.34 or before")):
        sp.from_dict(saved)
