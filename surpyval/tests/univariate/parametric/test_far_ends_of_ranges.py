"""A range or a window whose end is a very large number, for no limit.

Two ages that differ by rounding alone are one age. How much rounding can be
was a share of the width of a range as well, so with an end at 1e15 a failure
by 2 and a unit running at 5 were at the same age: a good fit was called "no
finite maximum", and had no Wald bounds."""

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric._maximum_exists import (
    LAST_DIGITS,
    ROUNDING,
    same_age,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError

INF = np.inf
LAWS = ["Weibull", "LogNormal", "LogLogistic"]


def _looked_at_once(T, windows, unit=1.0):
    data = {
        "xl": np.array([0, 2, 0, 3, 1, 5.0]) * unit,
        "xr": np.array([2, T, 3, T, 4, T]) * unit,
        "n": [3, 7, 4, 6, 5, 5],
    }
    if windows:
        data["tl"] = np.array([0, 0, 0, 0, 1, 1.0]) * unit
        data["tr"] = np.array([T] * 6) * unit
    return data


@pytest.mark.parametrize("windows", [True, False])
@pytest.mark.parametrize("name", LAWS)
def test_a_very_late_end_is_as_good_as_none(name, windows):
    law = getattr(sp, name)
    want = law.fit(**_looked_at_once(INF, windows))
    assert want.maximum == "verified"
    # (a LogLogistic's tail is long: 1e6 is not yet no limit for it)
    for T in (1e13, 1e15, 1e18, 1e100):
        got = law.fit(**_looked_at_once(T, windows))
        assert got.maximum == want.maximum, T
        assert got.maximum_exists is True, T
        np.testing.assert_allclose(got.params, want.params, rtol=1e-4)
        np.testing.assert_allclose(
            got.standard_errors(), want.standard_errors(), rtol=1e-3
        )
        np.testing.assert_allclose(
            got.cb([2.0, 6.0]), want.cb([2.0, 6.0]), rtol=1e-3
        )


@pytest.mark.parametrize("unit", [1e-6, 1e6])
def test_in_any_unit_of_time(unit):
    model = sp.Weibull.fit(**_looked_at_once(1e15, True, unit))
    want = sp.Weibull.fit(**_looked_at_once(INF, True))
    assert model.maximum == "verified"
    np.testing.assert_allclose(
        model.params, want.params * [unit, 1.0], rtol=1e-4
    )


def test_a_gamma_has_a_maximum_with_a_very_late_end():
    model = sp.Gamma.fit(**_looked_at_once(1e15, False))
    assert model.maximum == "verified"
    want = sp.Gamma.fit(**_looked_at_once(INF, False))
    np.testing.assert_allclose(model.params, want.params, rtol=1e-4)


def test_an_age_next_to_0_is_not_another_one():
    for T in (INF, 1e15):
        data = _looked_at_once(T, True)
        data["tl"][data["tl"] == 0] = 1e-300
        data["xl"][data["xl"] == 0] = 1e-300
        model = sp.Weibull.fit(**data)
        # (over 300 powers of ten the proof itself can stop short)
        assert model.maximum in ("verified", "not proven")
        assert model.maximum_exists is True


def test_what_is_one_age():
    ages = np.array([0.1, 0.5])
    for unit in (1e-6, 1.0, 1e6):
        for rounding in (ROUNDING, LAST_DIGITS):
            one = 0.1 * 3 * unit
            assert same_age(one, 0.3 * unit, ages * unit, rounding)
            assert not same_age(5 * unit, 2 * unit, ages * unit, rounding)
        # An edge at 0 has the size of the ages next to it
        near = np.array([-0.1, 0.1, 1e15]) * unit
        edge = (0.1 * 3 - 0.3) * unit
        assert same_age(edge, 0.0, near, LAST_DIGITS)
        assert same_age(edge, -edge / 2, near, LAST_DIGITS)
        assert not same_age(1e-9 * unit, 0.0, near, LAST_DIGITS)
    # ... not that of a very late one, and whole numbers are as they are
    assert not same_age(3.0, 0.0, np.array([1e15]), LAST_DIGITS)
    assert not same_age(2.0, 0.0, np.array([1e300, INF]), LAST_DIGITS)
    assert not same_age(5.0, 2.0, np.array([1e300]), ROUNDING)


def test_edges_that_are_0_but_for_rounding_touch_for_a_normal():
    # bins of 0.1 with one edge at 0, which comes out as 5.6e-17 once
    edge = 0.1 * 3 - 0.3
    assert 0 < edge < 1e-16
    data = {"xl": [-0.1, edge], "xr": [0.0, 0.1], "n": [4, 6]}
    with pytest.raises(NoFiniteMaximumError):
        sp.Normal.fit(**data)
