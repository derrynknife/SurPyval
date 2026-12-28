"""The slopes of the frailty models' likelihoods that are written by hand,
beside automatic differentiation and beside differences."""

import numpy as np
import pytest
from autograd import grad

from surpyval.recurrent import HPP, CoxLewis, CrowAMSAA, Duane
from surpyval.recurrent._baseline_slopes import baseline_slopes
from surpyval.recurrent.competing_risks.regression import (
    _cause_frailty_engine as engine,
)
from surpyval.recurrent.nested_frailty import _NestedGradient
from surpyval.tests.conformance.registry import CASE_BY_NAME, fitted

BASELINES = [
    (CrowAMSAA, [12.0, 1.3]),
    (Duane, [1.2, 0.05]),
    (CoxLewis, [-2.5, 0.01]),
    (CoxLewis, [-2.5, -0.03]),
    (CoxLewis, [-2.5, 0.0]),
    # (its cumulative intensity is a 0 times an infinity there)
    (CoxLewis, [-900.0, 15.0]),
    (HPP, [0.08]),
]


@pytest.mark.parametrize("dist, params", BASELINES)
def test_a_baseline_s_slopes_are_those_of_its_sums(dist, params):
    rng = np.random.default_rng(2521)
    events, ends = rng.uniform(1, 60, 20), rng.uniform(1, 60, 8)
    weight = rng.normal(size=8)

    def total(b):
        own = [b[j] for j in range(len(params))]
        parts = dist.log_iif(events, *own), weight * dist.cif(ends, *own)
        return sum(parts[0]) - sum(parts[1])

    np.testing.assert_allclose(
        baseline_slopes(dist, params, events, ends, weight),
        grad(total)(np.array(params)),
        rtol=1e-9,
    )


def test_a_baseline_without_a_formula_is_differentiated():
    class Own:
        def cif(self, x, a):
            return a**2 * x

        def log_iif(self, x, a):
            return 2 * np.log(1.0) + 0.0 * x + a

    x = np.array([1.0, 2.0])
    found = baseline_slopes(Own(), [3.0], x, x, np.array([1.0, 1.0]))
    np.testing.assert_allclose(found, [2.0 - 6.0 * 3.0])


@pytest.mark.parametrize("theta", [0.0, 1e-3, 0.3, 5.0])
@pytest.mark.parametrize("dist, params", BASELINES[:5])
def test_the_slope_with_event_types(dist, params, theta):
    histories = fitted(CASE_BY_NAME["CauseSpecificFrailty"])._lik.h
    lik = engine.CauseFrailtyLikelihood(histories, [dist, Duane])
    at = np.r_[params, 0.4, 1.1, 0.06, -0.3, theta]
    np.testing.assert_allclose(
        lik.gradient(at), grad(lik)(at), rtol=1e-8, atol=1e-9
    )


def _nested():
    model = fitted(
        CASE_BY_NAME["ProportionalIntensityNHPP[frailty=gamma,nested]"]
    )
    return model._lik, np.array(model._p(), dtype=float)


@pytest.mark.parametrize(
    "variances", [(0.4, 0.3), (0.02, 3.0), (5.0, 1e-3), (1e-5, 0.3)]
)
def test_the_slope_with_two_frailties(variances):
    lik, at = _nested()
    at[lik.k : lik.k + 2] = variances
    np.testing.assert_allclose(
        _NestedGradient(lik)(at), grad(lik)(at), rtol=1e-8, atol=1e-9
    )


@pytest.mark.parametrize("variances", [(0.0, 0.3), (0.4, 0.0), (0.0, 0.0)])
def test_the_slope_at_a_variance_of_0_is_the_one_into_its_range(variances):
    # (automatic differentiation has none there: the likelihood without the
    # frailty is another formula)
    lik, at = _nested()
    at[lik.k : lik.k + 2] = variances
    slope = _NestedGradient(lik)(at)
    for j in (lik.k, lik.k + 1):
        if at[j] > 0:
            continue
        h = 1e-4 * np.eye(at.size)[j]
        by = -3 * lik(at) + 4 * lik(at + h) - lik(at + 2 * h)
        assert slope[j] == pytest.approx(by / 2e-4, rel=1e-4)
