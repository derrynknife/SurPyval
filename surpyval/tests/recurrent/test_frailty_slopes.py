"""The slopes of the frailty models' likelihoods that are written by hand,
beside automatic differentiation and beside differences."""

from decimal import Decimal, localcontext

import numpy as np
import pytest
from autograd import grad

from surpyval.recurrent import (
    HPP,
    CoxLewis,
    CrowAMSAA,
    Duane,
    joint_frailty,
    shared_frailty,
)
from surpyval.recurrent._baseline_slopes import baseline_slopes
from surpyval.recurrent.competing_risks.regression import (
    _cause_frailty_engine as engine,
)
from surpyval.recurrent.nested_frailty import _NestedGradient
from surpyval.recurrent.parametric.spline_nhpp import SplineNHPP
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
def test_a_variance_of_0_is_left_to_differences(variances):
    # (the searches hold the likelihood level past that edge)
    lik, at = _nested()
    at[lik.k : lik.k + 2] = variances
    assert np.all(np.isnan(_NestedGradient(lik)(at)))


def test_a_parameter_that_has_run_to_0_is_left_to_differences():
    # (python's floats raised a ZeroDivisionError at 0)
    x, weight = np.array([1.0, 2.0]), np.array([1.0, 1.0])
    for dist, params in [
        (CrowAMSAA, [0.0, 1.2]),
        (CrowAMSAA, [3.0, 0.0]),
        (CrowAMSAA, [1e-200, 0.01]),
        (Duane, [1.2, 0.0]),
        (HPP, [0.0]),
    ]:
        assert np.all(np.isnan(baseline_slopes(dist, params, x, x, weight)))


def _clusters():
    """Six clusters of up to four items, each item with the number of events
    that its cluster's frailty expects: less than chance would spread them."""
    rng = np.random.default_rng(2521)
    x, i, c, of, item = [], [], [], {}, 0
    for cluster in range(6):
        shared = rng.gamma(1.5, 1 / 1.5)
        for _ in range(rng.integers(2, 5)):
            end = rng.uniform(20, 60)
            n = int(np.rint(shared * (end / 12) ** 1.2))
            x += [*np.sort(end * rng.uniform(size=n) ** (1 / 1.2)), end]
            i += [item] * (n + 1)
            c += [0] * n + [1]
            of[item] = cluster
            item += 1
    return {"x": x, "i": i, "c": c, "cluster": of}


def test_the_ends_from_a_variance_of_0_are_those_by_differences(monkeypatch):
    # With the slope into the range the ends were up to 0.09 of a standard
    # normal's scale short, and a search went to a variance of 1.8e308.
    model = CrowAMSAA.fit(**_clusters(), frailty="gamma", nested=True)
    assert model.theta_item == 0.0
    by_slopes = [model.param_cb(p, method="lr") for p in model.parameter_names]
    monkeypatch.setattr(type(model), "_neg_ll_gradient", lambda self: None)
    model = CrowAMSAA.fit(**_clusters(), frailty="gamma", nested=True)
    want = [model.param_cb(p, method="lr") for p in model.parameter_names]
    np.testing.assert_allclose(by_slopes, want, rtol=1e-9)


@pytest.mark.parametrize("theta", [2e-3, 0.3, 4.0])
@pytest.mark.parametrize(
    "case",
    [
        "Duane[frailty=lognormal]",
        "ProportionalIntensityNHPP[frailty=lognormal]",
    ],
)
def test_the_slope_with_a_log_normal_frailty(case, theta):
    model = fitted(CASE_BY_NAME[case])
    lik, at = model._lik, np.array(model._p(), dtype=float)
    at[lik.k] = theta
    np.testing.assert_allclose(
        shared_frailty._LikelihoodGradient(lik)(at),
        grad(lik)(at),
        rtol=1e-8,
        atol=1e-9,
    )


def _joint(time_scale, family, spline):
    """Forty units of up to six events, some watched from an age on, with
    two covariates."""
    rng = np.random.default_rng(2521)
    x, i, c, t, tl, Z = [], [], [], [], [], []
    for unit in range(40):
        end = rng.uniform(5, 20)
        entry = 0.4 * end if time_scale == "calendar" and unit % 3 else 0.0
        at = np.sort(rng.uniform(entry, end, rng.integers(0, 7)))
        x += [*at, end]
        i += [unit] * (at.size + 1)
        c += [0] * at.size + [1]
        t += [False] * at.size + [bool(rng.integers(0, 2))]
        tl += [entry] * (at.size + 1)
        Z += [rng.normal(size=2)] * (at.size + 1)
    units, _ = joint_frailty._prepare(
        x,
        np.array(Z),
        i,
        c,
        t,
        tl if time_scale == "calendar" else None,
        time_scale,
    )
    knots = None
    if spline:
        knots = SplineNHPP(knots=1)._for_events(units.event_times)
    return joint_frailty._Likelihood(units, units.Z, family, knots)


@pytest.mark.parametrize("family", ["gamma", "lognormal"])
@pytest.mark.parametrize("time_scale", ["calendar", "gap"])
@pytest.mark.parametrize(
    "theta, alpha",
    [(0.4, 1.2), (0.01, -2.0), (3.0, 0.0), (0.05, 40.0), (2.0, 300.0)],
)
def test_the_slope_of_a_joint_frailty(family, time_scale, theta, alpha):
    # (the last takes the adaptive rule)
    lik = _joint(time_scale, family, False)
    at = np.array([7.0, 1.3, 18.0, 1.7, theta, alpha, 0.2, -0.3, 0.1, 0.4])
    np.testing.assert_allclose(
        lik.slopes(at), grad(lik)(at), rtol=1e-8, atol=1e-8
    )


def test_the_slope_of_a_joint_frailty_over_a_spline():
    lik = _joint("calendar", "gamma", True)
    at = [-2.5, 1.3, 0.02, 18.0, 1.7, 0.4, 1.2, 0.2, -0.3, 0.1, 0.4]
    np.testing.assert_allclose(
        lik.slopes(at), grad(lik)(np.array(at)), rtol=1e-8, atol=1e-8
    )
    # (a spline that falls has no likelihood, and no slope)
    at[1] = -1.3
    assert np.all(np.isnan(lik.slopes(at)))


@pytest.mark.parametrize("theta", [1e-6, 0.4])
def test_the_slope_in_a_gamma_frailty_s_variance(theta):
    """Beside the closed form of the integral without a terminal term; the
    traced one has lost its digits at the small variance."""
    D, A = np.array([0.0, 3.0, 9.0]), np.array([1.0, 2.5, 4.0])
    *_, found = joint_frailty.log_frailty_slopes(
        D, A, 1.0, theta, "gamma", np.full(3, -np.inf)
    )
    with localcontext() as digits:
        digits.prec = 50
        t = Decimal(theta)

        def slope(d, a):
            # (of sum(log(1 + j t), j < d) - (d + 1 / t) log(1 + t a))
            a, inside = Decimal(a), 1 + t * Decimal(a)
            events = sum(j / (1 + j * t) for j in range(int(d)))
            return events - (int(d) + 1 / t) * a / inside + inside.ln() / t**2

        want = [float(slope(d, a)) for d, a in zip(D, A)]
    np.testing.assert_allclose(found, want, rtol=1e-8)


@pytest.mark.parametrize("family", ["gamma", "lognormal"])
def test_nodes_kept_from_the_last_look_change_no_digit(family):
    lik = _joint("calendar", family, False)
    first = np.array([7.0, 1.3, 18.0, 1.7, 0.4, 1.2, 0.2, -0.3, 0.1, 0.4])
    looks = [first, first * 1.01, first]
    alone = []
    for at in looks:
        joint_frailty._KEPT.clear()
        value = lik(at)
        joint_frailty._KEPT.clear()
        alone.append((value, lik.slopes(at).tolist()))
    joint_frailty._KEPT.clear()
    # (a late entry's integral and the one to the end: both are kept)
    assert [(lik(at), lik.slopes(at).tolist()) for at in looks] == alone
    assert len(joint_frailty._KEPT) == 2
