"""Whether there is a best answer, said before a fit (``_has_best_answer``),
against what the fits then find; and what can be said of a law that is only
known to its user (``fitters.declared_concave``)."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric._has_best_answer import has_best_answer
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
def test_the_verdict_is_what_the_fit_finds(name):
    rng = np.random.default_rng([20311, list(COUNTS).index(name)])
    dist = COUNTS[name]
    said = {True: 0, False: 0, None: 0}
    for size in rng.integers(2, 9, 30):
        k = rng.geometric(rng.uniform(0.15, 0.7), size).astype(float)
        c = rng.choice([0, 0, 0, 1, -1], size)
        data = sp.SurpyvalData(k, c)
        verdict = has_best_answer(dist, data)
        said[verdict.exists] += 1
        if verdict.exists is False:
            assert verdict.why
            with pytest.raises(NoFiniteMaximumError):
                quiet_fit(dist, data)
            continue
        model = quiet_fit(dist, data)
        if verdict.exists:
            assert model.maximum == "verified"
        else:
            assert "above" in verdict.why
            assert model.maximum in ("verified", "no finite maximum")
    assert said[True]


def test_the_verdicts_with_an_option_and_in_windows():
    counts = sp.SurpyvalData([0, 0, 1, 2, 2, 7, 15])
    assert has_best_answer(sp.NegativeBinomial, counts, zi=True).exists
    ones = sp.SurpyvalData([0, 4, 4])
    weibull = sp.Discretize(sp.Weibull)
    assert has_best_answer(weibull, ones, zi=True).exists is False
    seen = sp.SurpyvalData([2, 3, 3, 5, 9], tl=[0, 0, 1, 2, 3])
    assert has_best_answer(weibull, seen).exists
    assert has_best_answer(sp.NegativeBinomial, seen).exists is None
    ages = sp.SurpyvalData([1.0, 2.5, 4.0])
    three = sp.Hypoexponential._for_stages(3)
    assert has_best_answer(three, ages).exists is None
    assert has_best_answer(sp.Hypoexponential._for_stages(2), ages).exists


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
    verdict = has_best_answer(GOMPERTZ, DATA)
    assert verdict.exists is None and "VerdictGompertz" in verdict.why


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
