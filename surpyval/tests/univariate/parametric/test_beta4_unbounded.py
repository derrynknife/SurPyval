"""When a Beta4's likelihood has no upper limit (``_beta4_maximum``): against
the likelihood on the way that the proof takes, and, where it says that there
is a limit, against the likelihood at laws drawn close to the data. Seeds were
fixed before the first run."""

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric._beta4_maximum import unbounded
from surpyval.univariate.parametric._maximum_exists import failure_ranges
from surpyval.univariate.parametric._maximum_on_request import shown

B4 = sp.Beta4


def log_likelihood(data, params):
    with np.errstate(all="ignore"):
        return -float(B4._neg_ll_func(data, *params, 0.0, 0.0, 1.0))


def end_of(data):
    rows = failure_ranges(B4, data)
    return unbounded(rows.start, rows.end)


@pytest.mark.parametrize(
    "x, c, end",
    [
        ([2, 3, 5, 9], [0, 0, 0, 0], "a"),
        ([2, 3, 5, 9], [0, 0, 1, 1], "a"),
        # two found failed by the first failure's own age
        ([2, 2, 2, 5, 9], [0, -1, -1, 0, 1], "a"),
        # one found failed before it, and none running after the last
        ([1, 3, 5, 9], [-1, 0, 0, 0], "b"),
        ([1, 3, 9, 9], [-1, 0, 1, 0], "b"),
        # one found failed before it, and one running after the last
        ([1, 3, 5, 9], [-1, 0, 0, 1], None),
        # no failure at a known age
        ([1, 3, 5, 9], [1, -1, 1, -1], None),
    ],
)
def test_when_there_is_no_upper_limit(x, c, end):
    data = sp.SurpyvalData(x, c)
    assert end_of(data) == end
    if end is None:
        return
    # On the way of the proof the likelihood grows by a set amount for each
    # factor of 1,000
    x = np.asarray(data.x, dtype=float)
    exact = x[data.c == 0]
    at = exact.min() if end == "a" else exact.max()
    failures = np.sum(data.n[(data.c == 0) & (x == at)])
    others = np.sum(data.n[(data.c != 0) & (x == at)])
    shape = 0.5 * failures / (failures + others)
    slope = (1 - shape) * failures - shape * others
    values = []
    for d in (1e-6, 1e-9, 1e-12):
        if end == "a":
            params = (shape, 1.0, at - d, 20.0)
        else:
            params = (1.0, shape, 0.1, at + d)
        values.append(log_likelihood(data, params))
    np.testing.assert_allclose(np.diff(values), slope * np.log(1e3), rtol=1e-3)


@pytest.mark.parametrize("seed", range(3))
def test_where_there_is_one_no_law_goes_past_it(seed):
    """A unit found failed before the first failure and one running after
    the last: at 20,000 laws, most of them next to the data or a spike, no
    failure's density is above the ones of the proof."""
    rng = np.random.default_rng([20261236, seed])
    x = np.r_[1.0, np.sort(rng.uniform(1.5, 8, 5)), 8.5]
    data = sp.SurpyvalData(x, [-1, 0, 0, 0, 0, 0, 1])
    assert end_of(data) is None
    near = 10 ** rng.uniform(-9, 1, (20_000, 2))
    shapes = 10 ** rng.uniform(-3, 6, (20_000, 2))
    a, b = 1.0 - near[:, 0], 8.5 + near[:, 1]
    values = np.array(
        [
            log_likelihood(data, (*s, low, high))
            for s, low, high in zip(shapes[:2000], a, b)
        ]
    )
    h = min(x[1] - 1.0, 8.5 - x[-2])
    log_m = np.log(np.linspace(1 / h, 1e4, 200_000))
    most = max(
        5 * np.log(1 / h),
        np.max(5 * log_m - 7.5 * np.exp(log_m) / 4 + 2),
    )
    assert np.nanmax(values) <= most


def test_on_request():
    data = sp.SurpyvalData([2, 3, 5, 9])
    said = shown(B4, data, [2, 2, 1, 10])
    assert said.exists is False and "no upper limit" in said.reason
    data = sp.SurpyvalData([1, 3, 5, 9], [-1, 0, 0, 1])
    assert shown(B4, data, [2, 2, 0, 10]).exists is None
