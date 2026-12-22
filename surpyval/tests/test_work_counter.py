"""``surpyval.tests._work``: the count that stands in for a clock."""

import sys

import numpy as np
import pytest

from surpyval import ItemLifetime, SurpyvalData
from surpyval.tests._work import counted_work


def _items(k):
    return [ItemLifetime(j, observed=1.0 + j % 7) for j in range(k)]


def test_the_package_lines_grow_with_a_loop_over_items():
    # from_items walks its items in Python: its lines grow with them, and
    # the same call counts the same lines again
    counts = []
    for k in (100, 400, 400):
        items = _items(k)
        with counted_work() as work:
            SurpyvalData.from_items(items)
        counts.append(work.lines)
    assert counts[0] > 0
    assert counts[1] == counts[2]
    assert 3 * counts[0] < counts[1] < 5 * counts[0]


def test_the_tests_own_lines_are_not_counted():
    with counted_work() as work:
        total = 0
        for k in range(10_000):
            total += k
    assert work.lines == 0


def test_a_limit_stops_the_call_at_once():
    items = _items(2_000)
    with pytest.raises(AssertionError, match="more than 100 lines"):
        with counted_work(max_lines=100):
            SurpyvalData.from_items(items)


def test_the_peak_sees_a_large_array():
    with counted_work() as work:
        big = np.ones((2_000, 2_000))
        del big
    assert 32e6 <= work.peak < 40e6


def test_the_tracer_before_is_put_back():
    before = sys.gettrace()
    with counted_work():
        pass
    assert sys.gettrace() is before
    with pytest.raises(AssertionError):
        with counted_work(max_lines=1):
            SurpyvalData.from_items(_items(50))
    assert sys.gettrace() is before
