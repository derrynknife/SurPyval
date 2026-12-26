"""A joint model's prediction at the edges of its ages: the hazard at the
item's age now, which was 0, and at age 0, and the ages at which its marker is
not defined. The references are one-dimensional integrals over the level of a
marker that stays level, and the limit of the hazard an instant later."""

from __future__ import annotations

import numpy as np
import pytest

from surpyval import ItemLifetime, JointPH, Weibull
from surpyval.degradation import LogarithmicPath
from surpyval.tests._helpers import no_warnings, quietly
from surpyval.tests.univariate.joint.test_joint_infinity import Z, _fit
from surpyval.tests.univariate.joint.test_joint_late_ages import KINDS
from surpyval.tests.univariate.joint.test_joint_predict_steep import (
    NORMAL,
)
from surpyval.tests.univariate.joint.test_joint_predict_steep import (
    Z as DEVIATIONS,
)
from surpyval.tests.univariate.joint.test_joint_predict_steep import _level


@pytest.mark.parametrize("name", ["WeibullJointPH", "WeibullJointAFT"])
@pytest.mark.parametrize("slope", [0.5, 3.0])
def test_the_hazard_now(name, slope):
    # The mean of h exp(-H) over that of exp(-H), H = (t / 1000)^3 e^(slope z)
    prediction = _level(name, slope).predict(Z, given=400.0)
    H = 0.4**3 * np.exp(slope * DEVIATIONS)
    running = np.exp(-H) * NORMAL
    expected = np.sum(3.0 * H / 400.0 * running) / np.sum(running)
    for value in (
        no_warnings(prediction.hf, 400.0),
        no_warnings(prediction.df, 400.0),
        no_warnings(prediction.hf, [399.0, 400.0, 500.0])[1],
    ):
        np.testing.assert_allclose(value, expected, rtol=1e-6)
    # nothing of it before then, and what has not happened yet is as it was
    assert prediction.hf(399.0) == 0 == prediction.df(399.0)
    assert prediction.sf(400.0) == 1 and prediction.ff(400.0) == 0
    assert prediction.Hf(400.0) == 0


@pytest.mark.parametrize("name", KINDS)
def test_the_hazard_now_is_that_an_instant_later(name):
    model = _fit(name)
    for prediction in (
        model.predict([1.0], given=500.0),
        model.predict([1.0], markers={0.0: 3.1, 400.0: 3.9}, given=500.0),
    ):
        now, later = prediction.hf([500.0, 500.0 * (1 + 1e-9)])
        np.testing.assert_allclose(now, later, rtol=1e-6)
        assert now > 0


@pytest.mark.parametrize("name", ["WeibullJointPH", "WeibullJointAFT"])
def test_the_hazard_of_a_new_item(name):
    # As Weibull.hf(0): 0, the constant hazard, or inf
    def at(beta):
        model = _level(name, 0.8, beta)
        return model.predict(Z)

    for beta, limit in (
        (1.5, 0.0),
        (1.001, 0.0),
        (0.999, np.inf),
        (0.6, np.inf),
    ):
        assert at(beta).hf(0.0) == at(beta).df(0.0) == limit
        assert Weibull.from_params([1000.0, beta]).hf(0.0) == limit
    expected = np.exp(0.8**2 / 2) / 1000.0
    np.testing.assert_allclose(at(1.0).hf(0.0), expected, rtol=1e-9)
    np.testing.assert_allclose(at(1.0).df(0.0), expected, rtol=1e-9)


def test_the_hazard_of_a_new_item_whose_marker_starts_at_infinity():
    # a + b log(t): the hazard close to 0 goes as t^(beta - 1 + effect b),
    # and some items' b has the other sign than most
    rng = np.random.default_rng(1)
    level, rate = rng.normal(3.0, 0.4, 40), rng.normal(0.3, 0.1, 40)
    lives = 1000.0 * rng.weibull(2.0, 40)
    markers = []
    for a, b, life in zip(level, rate, lives):
        ages = np.linspace(0.05, 0.95, 6) * life
        read = a + b * np.log(ages) + rng.normal(0.0, 0.1, 6)
        markers.append(dict(zip(ages, read)))
    fit = quietly(JointPH(Weibull, LogarithmicPath).fit, lives, m=markers)
    values = dict(zip(fit.parameter_names, fit.params))
    values.update(beta=1.5, marker_effect=1.0, b=0.2, sd_b=0.5)
    model = fit.with_params([values[n] for n in fit.parameter_names])
    assert model.predict().hf(0.0) == np.inf
    values.update(marker_effect=0.0)
    model = fit.with_params([values[n] for n in fit.parameter_names])
    assert model.predict().hf(0.0) == 0.0


def test_a_saved_prediction_holds_the_hazard_now():
    prediction = _fit("WeibullJointPH").predict([1.0], given=500.0)
    saved = prediction.to_dict()
    assert saved["x"][0] == 500.0
    assert saved["hf"][0] == prediction.hf(500.0) > 0


@pytest.mark.parametrize("name", ["marker", "marker_interval"])
def test_the_markers_ages(name):
    read = getattr(_fit("WeibullJointPH").predict([1.0], given=500.0), name)
    for x in (-5.0, [100.0, -5.0], -np.inf):
        with pytest.raises(ValueError, match="starts at age 0. Give ages of"):
            read(x)
    with pytest.raises(ValueError, match="'x' holds an infinite age"):
        read([100.0, np.inf])
    # an age that is not known, and the lifetime's own answer to these
    assert np.isnan(read(np.nan)).all() and np.isfinite(read(0.0)).all()
    prediction = _fit("WeibullJointPH").predict([1.0], given=500.0)
    assert prediction.sf(-5.0) == 1 and 0 <= prediction.sf(np.inf) < 1


@pytest.mark.parametrize("reading", ["<2.8", -np.inf, np.nan, None])
def test_a_reading_below_a_limit_is_not_one_to_leave_out(reading):
    markers = {0.0: 3.0, 240.0: reading}
    said = (
        r"one finite number, or .* a tuple \(low, high\) .*; got "
        ".*not one below a limit of detection"
    )
    with pytest.raises(ValueError, match=said):
        _fit("WeibullJointPH").sf(400.0, [1.0], markers=markers, given=300.0)
    with pytest.raises(ValueError, match=said):
        ItemLifetime("A", right_censored=300.0, markers=markers)
