"""What ``maximum_exists`` and ``maximum_check()`` say of the growth models
(``recurrent/_maximum_checks.py``)."""

import copy
import warnings
from fractions import Fraction

import numpy as np
import pytest

from surpyval.recurrent import (
    ChangePoint,
    CoxLewis,
    CrowAMSAA,
    CrowAMSAADiscrete,
    Duane,
    GoelOkumoto,
    InflectionS,
    LittlewoodVerrall,
    LloydLipow,
    MusaOkumoto,
    RayleighDefects,
    YamadaDelayedS,
)
from surpyval.recurrent._maximum_checks import (
    gaps_check,
    intensity_check,
    stages_check,
)
from surpyval.recurrent.parametric._growth_proof import no_closest_curve
from surpyval.recurrent.parametric._inflection_cover import (
    best_inflection_exists,
    no_best_inflection,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.recurrent_utils import handle_xicn

TIMES = [1.0, 2.0, 3.0, 5.0, 8.0, 14.0, 30.0]
S_SHAPED = [5, 20, 30, 37, 42, 46, 50, 54, 59, 66, 76, 95]


@pytest.mark.parametrize(
    "dist, few, many",
    [
        (GoelOkumoto, 21, 50),
        (CoxLewis, 21, 50),
        (MusaOkumoto, 41, 100),
        (YamadaDelayedS, 4, 9),
        (RayleighDefects, 4, 9),
        (CrowAMSAA, 3, 8),
        (Duane, 3, 8),
    ],
)
def test_two_curves_that_are_as_good(dist, few, many):
    # Counts of two systems, from 1 to 3 and by 5: the likelihood depends on
    # the share that the curve rises by from 1 to 3 alone, and two curves have
    # the best one, few / many (docs/proofs/growth.rst, Theorem 4)
    model = dist.fit(
        [[1, 3], [0, 5]], i=[1, 2], c=[2, 2], n=[few, many], tl=[1, 0]
    )
    check = model.maximum_check()
    assert check.status == "proven"
    other = dist._as_good(model)
    assert f"{np.asarray(other)} are as good" in check.why
    assert not np.allclose(other, model.params, rtol=0.1)
    for params in (model.params, other):
        at = dist.cif(np.array([1.0, 3.0, 5.0]), *params)
        assert [at[1] - at[0], at[2]] == pytest.approx([few, many], rel=1e-4)
    assert model._neg_ll(other) == pytest.approx(
        model._neg_ll(model.params), abs=1e-6
    )


def test_one_peak_names_no_other():
    model = YamadaDelayedS.fit(TIMES)
    assert "as good" not in model.maximum_check().why


@pytest.mark.parametrize("dist", [GoelOkumoto, YamadaDelayedS, InflectionS])
def test_parameters_that_are_not_the_best_are_beaten(dist):
    model = dist.fit(S_SHAPED if dist is InflectionS else TIMES)
    best = model._neg_ll(model.params)
    moved = copy.copy(model)
    moved.params = np.asarray(model.params) * 1.2
    check = intensity_check(moved)
    assert check.status == "beaten"
    assert model._neg_ll(check.params) < moved._neg_ll(moved.params)
    assert model._neg_ll(check.params) >= best - 1e-6


def test_right_truncated_data_are_not_judged():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = GoelOkumoto.fit([1.0, 1.5, 2.0, 4.0], i=[1, 2, 3, 4], tr=10.0)
    assert intensity_check(model).status == "not known"
    assert model.maximum_exists is None


def test_gaps_and_stages():
    times = LittlewoodVerrall.from_params([3.0, 10.0, 2.0]).random(
        40, random_state=1
    )
    gaps = LittlewoodVerrall.fit(times, gaps=True)
    assert gaps.maximum_exists is True
    assert gaps_check(gaps).status == "proven"
    stages = CrowAMSAADiscrete.fit([5, 3, 2, 1], [20, 20, 20, 20])
    assert stages.maximum_exists is True
    assert stages_check(stages).status == "proven"
    line = LloydLipow.fit([5, 3, 2, 1], [20, 20, 20, 20])
    assert line.maximum_exists is True


def test_an_inflection_curve_that_no_fit_is_does_not_exist():
    # 1e6 events counted as by the rate 1 / (1 + 2 t)**2, which InflectionS
    # only tends to: a grid of that edge said that a curve is above it
    edges = np.linspace(0.0, 1.0, 11)
    share = edges / (1.0 + 2.0 * edges)
    n = np.round(1e6 * np.diff(share) / share[-1])
    data = handle_xicn(
        np.column_stack([edges[:-1], edges[1:]]),
        c=[2] * 10,
        n=n.astype(int),
        as_recurrent_data=True,
    )
    exists = best_inflection_exists(InflectionS, data, [3e6, 1e-3, -0.9995])
    none = no_best_inflection(InflectionS, data)
    assert not (exists and none)


@pytest.mark.parametrize(
    "dist", [GoelOkumoto, YamadaDelayedS, RayleighDefects, MusaOkumoto]
)
def test_a_least_squares_refusal_is_proven(dist):
    rng = np.random.default_rng([20261226, 31])
    refused = 0
    for _ in range(60):
        x = np.sort(10.0 * rng.beta(*rng.uniform(0.7, 3.0, 2), 8))
        data = handle_xicn(x, as_recurrent_data=True)
        none = no_closest_curve(dist, data)
        try:
            model = dist.fit(x, how="MSE")
        except ValueError:
            refused += 1
            assert none
            continue
        assert not none and np.isfinite(model.params).all()
    assert refused > 10


def test_what_is_fitted_is_the_likelihood_of_the_theorems():
    # A frailty, right truncation and a model of the user's own have others
    x, i = [1, 2, 3, 5, 9, 2, 4, 7, 1, 3], [1] * 5 + [2] * 3 + [3] * 2

    class Own(type(GoelOkumoto)):
        def cif(self, x, *params):
            return 1.0 * super().cif(x, *params)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        models = [
            GoelOkumoto.fit(x, i=i, frailty="gamma"),
            GoelOkumoto.fit([1.0, 1.5, 2.0, 4.0], i=[1, 2, 3, 4], tr=10.0),
            Own().fit([1, 2, 3, 10]),
        ]
    for model in models:
        check = model.maximum_check()
        assert model.maximum_exists is None and check.theorem == ""
        assert check.status == "not known"
    # A trials' fit by least squares has no likelihood to be the best of
    by_squares = LloydLipow.fit([5, 3, 2, 1], [20] * 4, method="least_squares")
    with pytest.raises(ValueError, match="no maximum to check"):
        by_squares.maximum_check()


@pytest.mark.parametrize("tau", [None, 6.0])
def test_a_change_at_its_limit_says_what_the_limit_is(tau):
    # The failures come faster to the end on each side of the change
    x = [2.0, 4.0, 5.0, 5.6, 6.0, 8.0, 9.0, 9.6, 9.9]
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        model = ChangePoint(MusaOkumoto, tau=tau).fit(
            [*x, 10.0], c=[0] * 9 + [1]
        )
    assert model.maximum == "no finite maximum"
    (message,) = [str(w.message) for w in said]
    assert "a constant rate on each side of the change at tau = " in message
    assert "fit ChangePoint(HPP, tau=...)" in message


@pytest.mark.parametrize("dist", [GoelOkumoto, MusaOkumoto])
def test_a_tie_of_the_mean_times_is_decided_exactly(dist):
    # Whole numbers with their mean just in the middle: no best fit
    with pytest.raises(NoFiniteMaximumError):
        dist.fit([1, 2, 3, 4], c=[0, 0, 0, 1])
    # A hair early there is one, though no search can tell it from the limit.
    # In tenths the tie is not one of the numbers held: those are 6e-17 early
    for x, end in (([1, 2, 3 - 1e-12], 4), ([0.1, 0.2, 0.3], 0.4)):
        assert 2 * sum(map(Fraction, map(float, x))) < 3 * Fraction(end)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = dist.fit([*x, end], c=[0, 0, 0, 1])
        assert model.maximum_exists is True
    with pytest.raises(NoFiniteMaximumError):
        GoelOkumoto.fit([1, 2, 3 + 1e-12, 4], c=[0, 0, 0, 1])
