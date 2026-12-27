"""The mean and the late quantiles of a joint model's prediction.

An item was said never to fail where its survival was still above 1e-12 (or
``1 - p``) a thousand times ``alpha`` past its age now. Where items differ
much in their hazard the survival is above that and falling: the mean was
``inf``, with a warning that it had levelled off, and is finite. The
references are closed forms: a hazard ``exp(s z)`` times an exponential's,
``z`` standard normal, has the mean ``alpha exp(s^2 / 2)``."""

from __future__ import annotations

import numpy as np
import pytest

from surpyval.tests._helpers import no_warnings
from surpyval.tests.univariate.joint.test_joint_infinity import (
    LINE,
    Z,
    _model,
    _slope_only,
)

NODES, STEP = np.linspace(-14.0, 14.0, 200001, retstep=True)
NORMAL = np.exp(-(NODES**2) / 2) / np.sqrt(2 * np.pi) * STEP


@pytest.mark.parametrize("spread", [0.5, 1.0, 3.0, 5.0])
def test_items_that_differ_much_have_a_mean(spread):
    prediction = _slope_only(spread).predict(Z)
    np.testing.assert_allclose(
        no_warnings(prediction.mean),
        1000.0 * np.exp(spread**2 / 2),
        rtol=1e-5,
    )


@pytest.mark.parametrize("spread", [0.5, 1.0, 3.0])
def test_items_that_differ_much_have_every_quantile(spread):
    prediction = _slope_only(spread).predict(Z)
    p = np.array([0.5, 0.99, 0.999, 0.9999])
    left = [
        np.exp(-t / 1000.0 * np.exp(spread * NODES)) @ NORMAL
        for t in no_warnings(prediction.qf, p)
    ]
    np.testing.assert_allclose(left, 1.0 - p, rtol=1e-4)
    assert prediction.qf(1.0) == np.inf


def test_a_mean_out_of_reach_says_so():
    # exp(50) times alpha, of lives to exp(180): a rule that stops short of
    # them would give a figure far too small
    prediction = _slope_only(10.0).predict(Z)
    assert prediction.sf(np.inf) == 0.0
    with pytest.warns(UserWarning, match="could not be worked out"):
        assert np.isnan(prediction.mean())
    assert np.isfinite(no_warnings(prediction.mean, 1e6))


def test_the_mean_is_infinite_where_some_never_fail():
    prediction = _model("WeibullJointPH", marker_effect=1.1, **LINE).predict(Z)
    never = float(prediction.sf(np.inf))
    with pytest.warns(UserWarning, match=f"levels off at about {never:.3g}"):
        assert prediction.mean() == np.inf
    assert np.isfinite(prediction.qf(1.0 - 1.1 * never))
    assert prediction.qf(1.0 - 0.9 * never) == np.inf
