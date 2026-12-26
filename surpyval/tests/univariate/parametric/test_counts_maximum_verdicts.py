"""Whether there is a best answer (``model.maximum_exists``) for the count
models, that none is refused without a proof, and what can be said of a law
that is only known to its user (``fitters.declared_concave``)."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric.fitters.concave import Coordinates
from surpyval.univariate.parametric.fitters.declared_concave import (
    refuted,
    shortfall_if_concave,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError

COUNTS = {
    "NegativeBinomial": sp.NegativeBinomial,
    "BetaGeometric": sp.BetaGeometric,
    "Geometric": sp.Geometric,
    "Discretize(Weibull)": sp.Discretize(sp.Weibull),
    "Discretize(LogNormal)": sp.Discretize(sp.LogNormal),
    "Discretize(Rayleigh)": sp.Discretize(sp.Rayleigh),
}


def quiet_fit(dist, *args, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dist.fit(*args, **options)


@pytest.mark.parametrize("name", COUNTS)
def test_whether_there_is_a_maximum_is_known_of_every_fit(name):
    """Refused, or proven to have one, or ended at the simpler law."""
    rng = np.random.default_rng([20311, list(COUNTS).index(name)])
    dist = COUNTS[name]
    said = {True: 0, None: 0}
    for size in rng.integers(2, 9, 30):
        k = rng.geometric(rng.uniform(0.15, 0.7), size).astype(float)
        c = rng.choice([0, 0, 0, 1, -1], size)
        try:
            model = quiet_fit(dist, k, c)
        except NoFiniteMaximumError:
            continue
        said[model.maximum_exists] += 1
        verified = model.maximum == "verified"
        assert model.maximum_exists is (True if verified else None)
        assert verified or model.maximum == "no finite maximum"
    assert said[True]


# -- no refusal without a proof ---------------------------------------------


def test_a_count_of_the_failures_refuses_nothing():
    """One failure and running units: each was refused for having fewer
    different failures than parameters, and each has a maximum."""
    x, c = [4, 2, 6, 9], [0, 1, 1, 1]
    three = quiet_fit(sp.Hypoexponential, x, c, stages=3)
    assert three.maximum == "not proven" and three.maximum_exists is True
    own = sp.Gompertz.fit(x, c)
    assert own.maximum == "verified"
    with pytest.warns(UserWarning, match="only 1 distinct failure"):
        mine = GOMPERTZ.fit(x, c)
    assert mine.neg_ll() == pytest.approx(own.neg_ll(), abs=1e-6)


def test_the_warning_is_only_where_nothing_is_known():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        GOMPERTZ.fit([1, 2, 3, 5])
        sp.Hypoexponential.fit([4, 2, 6, 9], [0, 1, 1, 1], stages=3)
        sp.Discretize(sp.InverseGaussian).fit([4, 9], [0, 1])


@pytest.mark.parametrize("name", ["LogLogistic", "ExpoWeibull", "Gamma"])
def test_failures_at_one_age_are_refused_with_the_proof(name):
    law = sp.PromotionTime(getattr(sp, name))
    with pytest.raises(NoFiniteMaximumError, match="every unit that failed"):
        law.fit([4, 4, 6, 9], [0, 0, 1, 1])


def test_three_stages_are_held_to_the_best_two():
    """There is a peak of three stages 0.008 below the best law of two, which
    three tend to as one takes no time: it was "not proven" and no more."""
    x = [3.132, 3.491, 1.394, 4.695, 1.547, 3.488, 0.139]
    two = sp.Hypoexponential.fit(x, stages=2)
    assert two.maximum == "verified"
    with pytest.warns(UserWarning, match="Hypoexponential with 2 stages"):
        three = sp.Hypoexponential.fit(x, stages=3)
    assert three.neg_ll() > two.neg_ll() + 0.005
    assert three.maximum == "no finite maximum"
    assert three.maximum_exists is None


@pytest.mark.parametrize(
    "fit",
    [
        lambda x, c: sp.Discretize(sp.Weibull).fit(x, c),
        lambda x, c: sp.PromotionTime(sp.Gamma).fit(x, c),
        lambda x, c: sp.PromotionTime(sp.Weibull).fit(x, c),
        lambda x, c: sp.NegativeBinomial.fit(x, c, fixed={"r": 2.0}),
        lambda x, c: sp.NegativeBinomial.fit(x, c),
        lambda x, c: sp.BetaGeometric.fit(x, c),
        lambda x, c: sp.Hypoexponential.fit(x, c, stages=2),
    ],
)
def test_a_lost_proof_leaves_the_fit_not_proven_in_silence(fit, monkeypatch):
    from surpyval.univariate.parametric import _chord_ceiling
    from surpyval.univariate.parametric.fitters import mle
    from surpyval.univariate.regression.distributional import _one_shape

    x, c = [1, 1, 1, 2, 3, 4, 9, 9, 9], [0, 0, 0, 0, 0, 0, 1, 1, 1]
    assert fit(x, c).maximum == "verified"
    monkeypatch.setattr(mle, "prove_in", lambda *a, **k: None)
    monkeypatch.setattr(_chord_ceiling, "ceiling", lambda *a, **k: None)
    monkeypatch.setattr(
        _one_shape, "prove", lambda *a, **k: _one_shape.Found(None)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert fit(x, c).maximum == "not proven"


# -- a law of the user's own --------------------------------------------------


def _law(name, H):
    return sp.CustomDistribution(
        name, H, ["nu", "b"], ((0, None), (0, None)), (0, np.inf)
    )


GOMPERTZ = _law(
    "VerdictGompertz", lambda x, nu, b: nu * (sp.np.exp(b * x) - 1)
)
#: The log hazard is a line in the age, with these numbers
LINE = Coordinates(
    frozenset({"exact", "right"}),
    (1,),
    lambda p: sp.np.array([sp.np.log(p[0] * p[1]), p[1]]),
    lambda t: sp.np.array([sp.np.exp(t[0]) / t[1], t[1]]),
    {},
)
DATA = sp.SurpyvalData([1, 2, 3, 4, 5, 5], c=[0, 0, 0, 0, 0, 1])


def test_nothing_is_claimed_of_a_users_law():
    model = GOMPERTZ.fit(DATA)
    assert model.maximum == "not proven"
    assert model.maximum_gap is None
    assert model.maximum_exists is None


def test_a_true_declaration_is_enough_for_a_proof():
    model = GOMPERTZ.fit(DATA)
    gap = shortfall_if_concave(GOMPERTZ, DATA, model.params, LINE)
    assert gap <= PROVEN_WITHIN
    # (the package's own Gompertz is the same law, and proven)
    own = sp.Gompertz.fit(DATA)
    assert own.maximum == "verified"
    assert model.neg_ll() == pytest.approx(own.neg_ll(), abs=1e-6)
    short = 1.01 * np.asarray(model.params)
    assert shortfall_if_concave(GOMPERTZ, DATA, short, LINE) is None


def test_a_false_declaration_is_caught():
    itself = Coordinates(
        frozenset({"exact", "right"}), (0, 1), sp.np.array, sp.np.array, {}
    )
    params = GOMPERTZ.fit(DATA).params
    assert refuted(GOMPERTZ, DATA, params, itself)
    assert shortfall_if_concave(GOMPERTZ, DATA, params, itself) is None
    assert not refuted(GOMPERTZ, DATA, params, LINE)


def test_a_declaration_is_for_the_rows_it_names():
    left = sp.SurpyvalData([1, 2, 3, 4], c=[0, 0, -1, 0])
    params = GOMPERTZ.fit(left).params
    assert shortfall_if_concave(GOMPERTZ, left, params, LINE) is None


# -- proportional odds on counts ----------------------------------------------


def _po_neg_ll(q, b, beta):
    """Units found failed by 4, 7, and one on count 7, and one running at 3."""
    z = np.array([2.9, 2.7, 2.1, 2.3])

    def sf(k, z):
        s = q ** (k**b)
        return s / (s + np.exp(beta * z) * (1 - s))

    chance = [
        1 - sf(4.0, z[0]),
        sf(6.0, z[1]) - sf(7.0, z[1]),
        sf(3.0, z[2]),
        1 - sf(7.0, z[3]),
    ]
    return -np.sum(np.log(chance))


@pytest.mark.parametrize(
    "a, b, beta, value",
    [
        (-6.455723645, 3.724201223, 0.1422151957, -3.3150885007),
        (-16.39652249, 5.13916332, 3.222911915, -3.3941070603),
    ],
)
def test_proportional_odds_on_counts_can_have_two_peaks(a, b, beta, value):
    """So no coordinates make a ``PO(DiscreteWeibull)`` concave, and its fit
    is "not proven". (Both found, and their curvature, at 40 digits.)"""
    at = np.array([a, b, beta])

    def f(v):
        return _po_neg_ll(np.exp(-np.exp(v[0])), v[1], v[2])

    assert f(at) == pytest.approx(-value, abs=1e-8)
    rng = np.random.default_rng(20312)
    for _ in range(200):
        assert f(at + 1e-3 * rng.normal(size=3)) > f(at)
    model = quiet_fit(
        sp.PO(sp.DiscreteWeibull),
        [4, 7, 3, 7],
        Z=np.array([[2.9], [2.7], [2.1], [2.3]]),
        c=[-1, 0, 1, -1],
    )
    assert model.maximum == "not proven"
    assert model.neg_ll() == pytest.approx(3.3150885007, abs=1e-6)
