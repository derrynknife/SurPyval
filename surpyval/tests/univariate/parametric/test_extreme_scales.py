"""Fits at extreme time scales.

The conformance suite changes the time unit by factors from 1e-6 to 731.
A change of unit only rescales the scale parameter, so the fit should be
the same far beyond that. These tests widen the range to 1e-150..1e150
and, for the Weibull, to 1e-200 and 1e300, and hold a fit that is not
verified there to one warning.
"""

import warnings
from typing import Any

import numpy as np
import pytest

import surpyval
from surpyval import (
    PH,
    Exponential,
    KaplanMeier,
    LogLogistic,
    LogNormal,
    Turnbull,
    Weibull,
)
from surpyval.univariate.regression import WeibullPH

SCALES = [1e-150, 1e-100, 1e-50, 1e50, 1e100, 1e150]
UNVERIFIED = "The maximum-likelihood search did not reach a verified maximum"
# An order that is not whole: it works, though the types ask for an integer
HALF: Any = 0.5


def _data():
    rng = np.random.default_rng(1)
    x = rng.weibull(2.0, 30) * 100
    c = (rng.random(30) < 0.3).astype(int)
    Z = rng.normal(size=(30, 2))
    return x, c, Z


def _silent(fit, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return fit(*args, **kwargs)


@pytest.mark.parametrize("s", SCALES)
def test_weibull_scale_invariant(s):
    x, *_ = _data()
    unit = Weibull.fit(x)
    m = _silent(Weibull.fit, x * s)
    assert m.maximum == "verified"
    np.testing.assert_allclose(
        [m.params[0] / s, m.params[1]], unit.params, rtol=1e-6
    )


@pytest.mark.parametrize("s", SCALES)
def test_exponential_scale_invariant(s):
    x, *_ = _data()
    unit = Exponential.fit(x)
    m = _silent(Exponential.fit, x * s)
    assert m.maximum == "verified"
    np.testing.assert_allclose(m.params[0] * s, unit.params[0], rtol=1e-6)


@pytest.mark.parametrize("s", SCALES)
def test_lognormal_scale_invariant(s):
    x, *_ = _data()
    unit = LogNormal.fit(x)
    m = _silent(LogNormal.fit, x * s)
    assert m.maximum == "verified"
    np.testing.assert_allclose(
        [m.params[0] - np.log(s), m.params[1]], unit.params, rtol=1e-6
    )


@pytest.mark.parametrize("s", SCALES)
def test_kaplan_meier_scale_invariant(s):
    x, *_ = _data()
    q = np.array([20.0, 50.0, 100.0, 150.0])
    np.testing.assert_array_equal(
        _silent(KaplanMeier.fit, x * s).sf(q * s), KaplanMeier.fit(x).sf(q)
    )


@pytest.mark.parametrize("s", SCALES)
def test_turnbull_scale_invariant(s):
    x, c, _ = _data()
    q = np.array([20.0, 50.0, 100.0, 150.0])
    np.testing.assert_allclose(
        _silent(Turnbull.fit, x * s, c=c).sf(q * s),
        Turnbull.fit(x, c=c).sf(q),
        rtol=1e-10,
    )


def test_weibull_scale_1e170():
    """At e3412770 ``Weibull.fit(x * 1e170)`` had alpha / 1e170 0.98473 and
    beta 0.97142 times the unit fit's, ``maximum == "unverified"``, and
    warned "did not reach a verified maximum": the slope of ``x / alpha``
    lost its digits, as the square of alpha is no double.
    """
    x, *_ = _data()
    s = 1e170
    unit = Weibull.fit(x)
    m = _silent(Weibull.fit, x * s)
    np.testing.assert_allclose(
        [m.params[0] / s, m.params[1]], unit.params, rtol=1e-3
    )
    assert m.maximum == "verified"


def test_weibull_scale_1e_minus_200():
    """At e3412770 ``Weibull.fit(x * 1e-200)`` gave the right parameters to
    1e-5 but ``maximum == "unverified"``, with the warning.
    """
    x, *_ = _data()
    m = _silent(Weibull.fit, x * 1e-200)
    assert m.maximum == "verified"


@pytest.mark.parametrize("scale", [1e170, 1e200, 1e300])
def test_weibull_ph_far_out_is_the_unit_fit_rescaled(scale):
    x, c, Z = _data()
    unit = WeibullPH.fit(x, Z, c)
    m = _silent(WeibullPH.fit, x * scale, Z, c)
    assert m.maximum == "verified"
    assert m.params[0] / scale == pytest.approx(unit.params[0], rel=1e-4)
    np.testing.assert_allclose(m.params[1:], unit.params[1:], rtol=1e-4)


def test_an_unverified_ph_fit_far_out_warns_once():
    """A regression whose maximum is not verified says so once (Design
    Principle 22). At e3412770 ``WeibullPH.fit(x * 1e200, Z, c)`` said it
    twice: the baseline's fit for the start values (``optimised_fit.py``)
    as well as the regression's own search (``_fit_skeleton.py``)."""
    x, c, Z = _data()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        model = PH(LogLogistic).fit(x * 1e200, Z, c)
    assert model.maximum == "unverified"
    found = [w for w in record if str(w.message).startswith(UNVERIFIED)]
    assert len(found) == 1


@pytest.mark.parametrize(
    "ask, expected",
    [
        # each an OverflowError (or a ZeroDivisionError): Python's power of
        # two floats, where numpy's is infinite
        (lambda: surpyval.Weibull.sf(1000, 1, 110), 0.0),
        (lambda: surpyval.Weibull.Hf(1000.0, 1.0, 110.0), np.inf),
        (lambda: surpyval.Normal.df(1.0, 0.0, 1e-160), 0.0),
        (lambda: surpyval.Rayleigh.sf(2.0, 1e-160), 0.0),
        (lambda: surpyval.Rayleigh.hf(1e10, 1e160), 1e-310),
        (lambda: surpyval.LogNormal.mean(0.0, 1e155), np.inf),
        (lambda: surpyval.LogLogistic.qf(1, 5, 2), np.inf),
    ],
)
def test_a_python_number_too_far_for_its_power(ask, expected):
    assert ask() == pytest.approx(expected, rel=1e-9, abs=0.0)


# Expected: mpmath, 60 digits, from the closed forms (the logistic's and
# the Gumbel's by its quadrature over the density).
@pytest.mark.parametrize(
    "ask, expected",
    [
        # each an OverflowError before, and infinite
        (lambda: surpyval.Weibull.moment(2, 1e200, 2.0), np.inf),
        (lambda: surpyval.GeneralizedGamma.mean(0.0, 1e160, 0.5), np.inf),
        (lambda: surpyval.LogNormal.moment(1, 0.0, 1e160), np.inf),
        (lambda: surpyval.Uniform.moment(2, 0.0, 1e200), np.inf),
        (lambda: surpyval.Poisson.moment(2, 1e200), np.inf),
        (lambda: surpyval.Geometric.moment(2, 1e-300), np.inf),
        (lambda: surpyval.Weibull.moment(2, 10**200, 2), np.inf),
        (lambda: surpyval.Exponential.moment(m=2, failure_rate=1e200), 0.0),
        # ... and finite, though a square on the way is not
        (lambda: surpyval.Normal.entropy(0.0, 1e160), 369.83255341225198),
        (lambda: surpyval.Normal.entropy(0, 10**160), 369.83255341225198),
        (lambda: surpyval.LogNormal.entropy(1.0, 1e160), 370.83255341225198),
        (lambda: surpyval.Uniform.moment(3, -1e200, 1e200), 0.0),
        (lambda: surpyval.Gompertz.moment(2, 0.0, 1e200), 0.0),
        (
            lambda: surpyval.Exponential.moment(200, 1000.0),
            7.886578673647905e-226,
        ),
        (lambda: surpyval.BirnbaumSaunders.moment(2, 1e100, 1e-160), 1.5e80),
        # nan, 0 or infinite before
        (lambda: surpyval.Normal.entropy(0.0, 1e-200), -459.09808006560446),
        (lambda: surpyval.Normal.moment(3, 1e-200, 1e160), 3e120),
        (lambda: surpyval.Normal.moment(3, 0.0, 1e160), 0.0),
        (
            lambda: surpyval.Weibull.moment(2, 1e-160, 0.01),
            7.8865786736479049e54,
        ),
        (lambda: surpyval.Weibull.mean(1e-300, 0.005), 7.8865786736479052e74),
        (lambda: surpyval.BirnbaumSaunders.mean(1e160, 1e-300), 5e19),
        (lambda: surpyval.InverseGaussian.moment(2, 1e-160, 1e-300), 1e-180),
        (lambda: surpyval.Gamma.moment(2, 1e-200, 1e-200), 1e200),
        (lambda: surpyval.Beta4.moment(2, 2.0, 3.0, -1e200, 1e200), np.inf),
        (lambda: surpyval.BetaGeometric.moment(2, 1e200, 1e200), 6.0),
        (lambda: surpyval.Gumbel.moment(3, 1.0, 1e160), -np.inf),
        # a third of it before: the terms left lost to one that cancels
        (
            lambda: surpyval.Logistic.moment(3, 1.0, 1e100),
            9.8696044010893589e200,
        ),
    ],
)
def test_2043_a_moment_or_entropy_at_extreme_parameters(ask, expected):
    assert _silent(ask) == pytest.approx(expected, rel=1e-12, abs=0.0)


@pytest.mark.parametrize(
    "ask, expected",
    [
        # nan from alpha = 172: gamma(alpha) is past the doubles
        (lambda: surpyval.Gamma.moment(2, 200.0, 1.0), 40200.0),
        # infinite, as the mean is from a shape of 1; it was nan
        (lambda: surpyval.LogLogistic.moment(2, 10.0, 1.5), np.inf),
        (lambda: surpyval.LogLogistic.moment(2, 10.0, 2.0), np.inf),
        (lambda: surpyval.LogLogistic.moment(2, 3.0, 2.5), 38.482535956161424),
        (lambda: surpyval.Logistic.moment(6, 1.0, 2.0), 101936.59885780168),
        (lambda: surpyval.Gumbel.moment(5, 1.0, 2.0), -2247.1807714076322),
        (lambda: surpyval.GumbelLEV.moment(3, -3.0, 1.0), -23.773310507076801),
        (lambda: surpyval.Weibull.moment(HALF, 3.0, 2.0), 1.5699351423663697),
        (lambda: surpyval.Gamma.moment(HALF, 3.0, 2.0), 1.1749820037332817),
    ],
)
def test_2043_moments_at_ordinary_parameters(ask, expected):
    assert _silent(ask) == pytest.approx(expected, rel=1e-12, abs=0.0)


@pytest.mark.parametrize(
    "ask, expected",
    [
        # each an OverflowError: a coefficient past the doubles
        (
            lambda: surpyval.Exponential.moment(200, 50.0),
            1.2673243309726426e35,
        ),
        (
            lambda: surpyval.InverseGaussian.moment(200, 0.5, 30.0),
            1.4287843411159411e41,
        ),
        (
            lambda: surpyval.BirnbaumSaunders.moment(200, 0.1, 0.5),
            272045518948.35223,
        ),
        # it took a derivative for each order, and did not end
        (
            lambda: surpyval.Logistic.moment(200, 1.0, 0.05),
            2.3811082804250447e123,
        ),
        # the terms of its sum reach 1e36 with either sign
        (
            lambda: surpyval.Gumbel.moment(100, 1.0, 0.05),
            1.5174502106190412e19,
        ),
        # right before too
        (lambda: surpyval.Normal.moment(300, 1.0, 0.5), 3.935660243502935e230),
    ],
)
def test_2043_a_moment_of_a_high_order(ask, expected):
    assert _silent(ask) == pytest.approx(expected, rel=1e-11, abs=0.0)


def test_2043_a_models_moment_beyond_the_doubles():
    # the binomial sum over an offset of 0 took 0 times infinity: nan
    weibull = Weibull.from_params([1e200, 2.0])
    assert _silent(weibull.moment, 3) == np.inf
    # each an OverflowError
    late = Weibull.from_params([1.0, 2.0], gamma=1e200)
    assert _silent(late.moment, 2) == np.inf
    early = Weibull.from_params([1.0, 2.0], gamma=-1e200)
    assert _silent(early.moment, 3) == -np.inf
    gamma = surpyval.Gamma.from_params([200.0, 1.0])
    assert _silent(gamma.var) == pytest.approx(200.0, rel=1e-10)


def test_a_number_asked_for_as_a_number_is_answered_with_one():
    for value in (
        surpyval.NegativeBinomial.sf(3, 3, 0.4),
        surpyval.BetaGeometric.hf(0, 2.0, 3.0),
        surpyval.Weibull.sf(3, 2.0, 1.5),
    ):
        assert isinstance(value, float)


def test_the_mean_residual_life_of_a_rayleigh_with_a_huge_scale():
    # the mean, sigma * sqrt(pi / 2), from an age that is nothing to it
    for sigma in (1e100, 1e160, 1e300):
        found = surpyval.Rayleigh.mrl(2.0, sigma)
        assert found == pytest.approx(sigma * np.sqrt(np.pi / 2), rel=1e-9)


def test_a_truncated_rayleigh_has_a_bound_on_its_mean_residual_life():
    # The deviance tends to 1.741 as sigma grows, so at 95% there is no
    # upper end; the search went there and raised an OverflowError.
    model = surpyval.Rayleigh.fit([9.0, 4.5, 2.4, 2.0, 9.5], tr=11.0)
    lower, upper = model.mrl_cb(2.0, method="lr")
    assert lower == pytest.approx(2.5517679, rel=1e-6)
    assert upper > 1e100
    assert np.isfinite(model.mrl_cb(2.0, method="lr", alpha_ci=0.2)).all()
