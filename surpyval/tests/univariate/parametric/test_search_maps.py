"""The maps between a parameter and the scale that a fit searches on
(``fitters.ParameterMap``)."""

import warnings

import autograd.numpy as anp
import numpy as np
import pytest
from autograd import grad

from surpyval.univariate.parametric.fitters import ParameterMap

TWO_LIMITS = [(0, 1), (-0.3, 0.3), (2.0, 7.0)]


def _written_out(low, high):
    """The map back of a parameter between two limits, with a plain tanh."""
    if (low, high) == (0, 1):
        return lambda u: (anp.tanh(u / 10) + 1) / 2
    lo, width = float(low), float(high) - float(low)
    return lambda u: lo + width * (anp.tanh(u / 10) + 1) / 2


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("limits", TWO_LIMITS)
def test_a_parameter_between_two_limits_is_mapped_as_ever(limits, side):
    """Values and slopes to the last digit, as far as they were numbers."""
    inverse, plain = ParameterMap(*limits).inverse, _written_out(*limits)
    for u in (0.0, 1.0, 100.0, 3554.0, 3555.5, 3556.0, 6900.0):
        assert inverse(side * u) == plain(side * u)
        with np.errstate(over="ignore"):
            assert grad(inverse)(side * u) == grad(plain)(side * u)
    for u in (0.0, 1.0, 100.0):
        assert grad(grad(inverse))(side * u) == grad(grad(plain))(side * u)


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("limits", TWO_LIMITS)
def test_far_out_it_is_level_and_not_unknown(limits, side):
    """The second derivative was nan from 7,100 on, where cosh overflows."""
    inverse = ParameterMap(*limits).inverse
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for u in (7200.0, 1e5, 1e8, 1e300):
            assert inverse(side * u) == limits[side > 0]
            assert grad(inverse)(side * u) == 0.0
            assert grad(grad(inverse))(side * u) == 0.0


@pytest.mark.parametrize("limits", [(0, None), (None, 3.0)])
def test_with_one_limit_every_derivative_is_a_number(limits):
    inverse = ParameterMap(*limits).inverse
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for u in (0.0, 1.0, -1.0, 7200.0, -7200.0, 1e8, -1e8):
            for f in (inverse, grad(inverse), grad(grad(inverse))):
                assert np.isfinite(f(u))
