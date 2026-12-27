"""A Gompertz fitted to units inspected once, whose hazard falls over the
first few ages: the search went past the peak, to where the likelihood is
level."""

import warnings

import numpy as np
import pytest

import surpyval as sp


@pytest.mark.parametrize("unit", [0.01, 1.0, 100.0])
def test_the_peak_is_found_in_any_unit_of_age(unit):
    # It ended at a shape of -423 for ages from 5 to 11,000, 0.36 lower, and
    # said nothing.
    rng = np.random.default_rng(252)
    n = int(rng.choice([8, 20, 50, 150]))
    shape = rng.choice([0.5, 0.8, 1.5])
    rng.choice([0.01, 1, 100])
    x = np.round(10 * rng.weibull(shape, n) + 0.05, 2) * unit
    c = rng.choice([1, -1], n)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.Gompertz.fit(x, c)
    assert model.neg_ll() == pytest.approx(103.5994455, abs=1e-6)
    np.testing.assert_allclose(
        model.params * unit, [-8.34394, 6.07642], rtol=1e-4
    )


def test_a_sample_without_such_a_peak_keeps_its_answer():
    # Where the likelihood is highest in the limit a lower peak is not taken
    # for it.
    rng = np.random.default_rng(237)
    n = int(rng.choice([8, 20, 50, 150]))
    shape, unit = rng.choice([0.5, 0.8, 1.5]), rng.choice([0.01, 1, 100])
    x = np.round(10 * rng.weibull(shape, n) + 0.05, 2) * unit
    c = rng.choice([1, -1], n)
    with pytest.warns(UserWarning, match="No finite maximum"):
        model = sp.Gompertz.fit(x, c)
    assert model.neg_ll() < 103.7596333
