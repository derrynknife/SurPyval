"""An end of 1e15 written for "no end" says nothing of the ages (#2515): the
fit is that of a range or a window that is open there. A search started from
the middle of such a range, and for a Gumbel the curvature was nan."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric._maximum_exists import (
    LAST_DIGITS,
    Ranges,
    meeting_time,
    same_age,
)
from surpyval.univariate.parametric.fitters.windowed_proof import check_fit
from surpyval.utils.no_maximum import NoFiniteMaximumError

INF = np.inf
FAR = [1e6, 1e13, 1e14, 1e15, 1e18, 1e100]
FREE = [sp.Normal, sp.Logistic, sp.Gumbel, sp.GumbelLEV]
POSITIVE = [sp.Weibull, sp.LogNormal, sp.LogLogistic, sp.Gamma]


def _ranges(end, start=0.0):
    return dict(
        xl=[start, 2, 1, 3, 1, 5],
        xr=[2, end, 3, end, 4, end],
        n=[3, 7, 4, 6, 5, 5],
    )


def _known(end):
    return dict(
        xl=[2, 3, 5, 7, 4, 1], xr=[2, 3, end, 7, 4, end], n=[3, 2, 4, 1, 2, 3]
    )


def _windows(end):
    return dict(
        xl=[0, 2, 0, 3, 1, 5],
        xr=[2, end, 3, end, 4, end],
        n=[3, 7, 4, 6, 5, 5],
        tl=[0, 0, 0, 0, 1, 1],
        tr=[end] * 6,
    )


def _ages_in_windows(end):
    return dict(
        x=[2, 3, 5, 7, 4, 9],
        c=[0, 0, 1, 0, -1, 1],
        n=[3, 2, 4, 1, 2, 3],
        tl=[0, 1, 1, 0, 0, 2],
        tr=[end] * 6,
    )


def _said(dist, data, label=True):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = dist.fit(**data)
        numbers = np.r_[
            model.neg_ll(),
            model.params,
            np.sqrt(np.diag(model.covariance())),
            np.ravel(model.cb([4.0])),
        ]
    return (model.maximum, model.maximum_exists), numbers


def _alike(dist, data, open_ended):
    label, numbers = _said(dist, open_ended)
    for end in FAR:
        found, there = _said(dist, data(end))
        assert found == label, end
        np.testing.assert_allclose(there, numbers, rtol=2e-3, err_msg=str(end))


@pytest.mark.parametrize("data", [_ranges, _known])
@pytest.mark.parametrize("dist", FREE + POSITIVE)
def test_a_range_to_a_far_end_is_an_open_one(dist, data):
    _alike(dist, data, data(INF))


@pytest.mark.parametrize("dist", FREE + [sp.Weibull, sp.LogNormal])
def test_at_the_largest_numbers_the_estimates_hold(dist):
    """(The curvature is not always known there: 1e300 squared is no
    number.)"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        there = dist.fit(**_ranges(1e300))
    want = dist.fit(**_ranges(INF))
    np.testing.assert_allclose(there.params, want.params, rtol=1e-3)


@pytest.mark.parametrize("dist", FREE)
def test_so_is_one_from_a_far_start(dist):
    _alike(dist, lambda end: _ranges(end, -end), _ranges(INF, -INF))


@pytest.mark.parametrize("data", [_windows, _ages_in_windows])
@pytest.mark.parametrize("dist", [sp.Weibull, sp.LogNormal])
def test_a_window_to_a_far_end_is_an_open_one(dist, data):
    _alike(dist, data, data(INF))


@pytest.mark.parametrize("dist", POSITIVE)
def test_a_start_next_to_0_is_0(dist):
    label, numbers = _said(dist, _ranges(INF))
    for start in (1e-300, 1e-100):
        found, there = _said(dist, _ranges(INF, start))
        assert found == label
        np.testing.assert_allclose(there, numbers, rtol=2e-3)


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
@pytest.mark.parametrize("dist", [sp.Weibull, sp.Normal])
def test_ages_that_differ_in_the_last_digit_are_still_one(dist, unit):
    edge = 0.3 * unit
    above = np.nextafter(edge, INF)
    with pytest.raises(NoFiniteMaximumError, match="that only touch"):
        dist.fit(
            xl=[0.1 * unit, above, above],
            xr=[edge, 0.5 * unit, 1e15 * unit],
        )


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
def test_an_edge_at_0_is_measured_by_the_ages_beside_it(unit):
    off = (0.1 * 3 - 0.3) * unit
    assert off > 0

    def met(start, end):
        rows = Ranges(
            np.array(start, dtype=float),
            np.array(end, dtype=float),
            np.ones(len(start)),
            np.ones(len(start), dtype=bool),
        )
        return meeting_time(rows, LAST_DIGITS)

    tenth = 0.1 * unit
    assert met([-tenth, off], [0.0, tenth]) == (off, 0.0)
    assert met([-tenth, off, off], [0.0, tenth, 1e15 * unit]) == (off, 0.0)
    # but not by an end that is far off
    for far in FAR:
        assert met([-5.0 * unit, 3.0 * unit], [0.0, far * unit]) is None


@pytest.mark.parametrize("dist", FREE + POSITIVE[:1])
@pytest.mark.parametrize("off", [10, 100, 1000])
def test_edges_that_are_differences_of_larger_numbers_touch(dist, off):
    edge = (off + 0.1) - off
    assert edge != 0.1 and abs(edge - 0.1) < 1e-12
    first, second = sorted([edge, 0.1])
    with pytest.raises(NoFiniteMaximumError, match="that only touch"):
        dist.fit(xl=[0, second], xr=[first, 0.2])


def test_two_ages_far_from_any_other_are_two():
    ages = np.array([1e15])
    assert not same_age(5.1, 2.5, ages, LAST_DIGITS)
    # nanoseconds since 1970, an hour's ranges, a millisecond between them
    now, hour = 1.7e18, 3.6e12
    ages = np.array([now - hour, now + hour])
    assert not same_age(now + 1e6, now, ages, LAST_DIGITS)


@pytest.mark.parametrize("end", [1e5, 1e9, 1e15, 1e17, 1e18, 1e100])
@pytest.mark.parametrize("dist", FREE)
def test_windows_that_all_end_far_off_hide_no_maximum(dist, end):
    """The ages were measured from the middle of all the ends, 5e17, and had
    no digits left: a good fit was taken for one that ran off."""
    ages = dict(x=[2, 3, 5, 7, 4, 9], c=[0, 0, 1, 0, 0, 1], tl=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        there = dist.fit(**ages, tr=end)
    want = dist.fit(**ages)
    assert there.maximum in ("verified", "not proven")
    np.testing.assert_allclose(there.params, want.params, rtol=1e-3)


@pytest.mark.parametrize("end", [1e6, 1e9, 1e18])
@pytest.mark.parametrize("dist", FREE)
def test_a_window_to_a_far_end_is_not_proven_of_other_data(dist, end):
    """The far end was read as the last age, and the best member of the data
    with a window that ends there was proven to be the best of these."""
    x = [2.0, 3.0, 5.0, 7.0, 4.0, 8.5]

    def verdict(params):
        data = sp.SurpyvalData(x=x, tr=[end] * 6)
        return check_fit(dist, data, params)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wrong = dist.fit(x, tr=[8.500001] * 6).params
        right = dist.fit(x).params
    assert verdict(wrong).gap is None
    # (what is said of the right one is no better member than it)
    found = verdict(right)
    assert found.gap is None or found.gap < 1e-5


@pytest.mark.parametrize("end", [1e5, 1e6, 1e8])
@pytest.mark.parametrize("tl", [None, 0])
@pytest.mark.parametrize("name", ["Gumbel", "GumbelLEV", "Gompertz"])
def test_an_end_far_off_that_leaves_digits_keeps_its_proof(name, tl, end):
    # (six ages keep nine digits beside 1e8: the ceiling is made on them all)
    late = {} if tl is None else {"tl": tl}
    model = getattr(sp, name).fit([2, 3, 5, 7, 4, 8.5], tr=end, **late)
    assert model.maximum == "verified"


@pytest.mark.parametrize("start", [1e5, 1e7, 1e9, 1e13, 1e18])
@pytest.mark.parametrize("seed", range(8))
def test_a_far_start_is_a_far_end_in_a_mirror(seed, start):
    # (two numbers of the size of such a start cancelled, and their last
    # digits were a peak that is not there: a right fit was "beaten")
    rng = np.random.default_rng([25150, seed])
    x = np.round(rng.uniform(1, 9, 7), 1)
    c = rng.choice([0, 0, 0, 1], 7)
    tl = np.where(rng.random(7) < 0.7, -start, -np.inf)
    tr = np.where(rng.random(7) < 0.4, x + 3.0, np.inf)
    model = sp.Logistic.fit(x, c=c, tl=tl, tr=tr)
    mirror = sp.Logistic.fit(-x, c=-c, tl=-tr, tr=-tl)
    np.testing.assert_allclose(model.params[0], -mirror.params[0], rtol=1e-5)
    assert model.maximum == mirror.maximum
    status = model.maximum_check().status
    assert status == mirror.maximum_check().status
    assert status != "beaten"
