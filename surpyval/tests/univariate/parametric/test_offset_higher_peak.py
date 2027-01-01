"""A fit with an offset goes on to a higher peak of its likelihood than the one
its search stopped at (#2564), which can be a narrow one next to the first
failure. What is looked for is checked against ``highest_peak``, which finds
every peak."""

import numpy as np
import pytest

import surpyval as surv
from surpyval.univariate.parametric.fitters.offset_higher_peak import (
    higher_offset_peak,
)
from surpyval.univariate.parametric.fitters.offset_profile import highest_peak

X, N = [10, 10.57, 17.94, 23.76], [1, 72, 94, 75]
EARLY = [5.46, 6.52, 8.39]


def _issue(early):
    k = len(EARLY) if early else 0
    return {
        "x": EARLY[:k] + X,
        "c": [1] * k + [0] * 4,
        "n": [1] * k + N,
    }


@pytest.mark.parametrize("early", [False, True])
def test_the_fit_goes_to_the_higher_of_two_peaks(early):
    """It stopped at -735.377 (-735.399 with the units still running)."""
    model = surv.Weibull.fit(**_issue(early), offset=True)
    assert -model.neg_ll() == pytest.approx(-729.1985319, abs=1e-6)
    assert model.gamma == pytest.approx(9.9952917, abs=1e-6)
    assert model.params == pytest.approx([7.726664, 1.0917782], rel=1e-6)
    solved = surv.Weibull.fit(**_issue(early), offset=True, solve=True)
    assert model.gamma == pytest.approx(solved.gamma, abs=1e-8)
    assert model.maximum == "local maximum"
    assert model.maximum_check().status == "proven"


def test_the_other_peak_is_listed_once_they_are_counted():
    model = surv.Weibull.fit(**_issue(False), offset=True)
    assert model.solution.count_optima().number == 2
    (other,) = model.other_peaks
    assert other.gamma == pytest.approx(5.03478, abs=1e-5)
    assert other.below == pytest.approx(735.3771663 - 729.1985319, abs=1e-6)


def _sets(how_many):
    """Data with one early failure and then three batches, which often leave
    two peaks or more, some with units still running and found failed."""
    rng = np.random.default_rng(2564)
    for _ in range(how_many):
        x = 10 + np.array([0, 0.57, 7.9, 13.8]) * rng.uniform(0.8, 1.25, 4)
        c, n = np.zeros(4, int), np.r_[1, rng.integers(50, 100, 3)]
        if rng.random() < 0.5:
            x, c, n = np.r_[rng.uniform(4, 9), x], np.r_[1, c], np.r_[1, n]
        if rng.random() < 0.2:
            x, c, n = np.r_[x, 20.0], np.r_[c, -1], np.r_[n, 3]
        yield surv.SurpyvalData(x=x, c=c, n=n)


def _sees_the_highest(dist, data, every):
    """From the lowest peak, the look finds the highest of ``every``; and
    from the highest it finds none."""
    top, low = every.tops[0], every.tops[-1]
    found = higher_offset_peak(dist, data, low.gamma, low.log_likelihood)
    assert found.gamma == pytest.approx(top.gamma, abs=1e-9)
    assert found.log_likelihood == pytest.approx(top.log_likelihood)
    at = top.gamma, top.log_likelihood
    assert higher_offset_peak(dist, data, *at) is None


def test_the_look_sees_the_highest_peak():
    """Several of these sets have more than one (so that the test is of
    something)."""
    several = 0
    for data in _sets(20):
        every = highest_peak(surv.Weibull, data)
        if every is not None and every.peaks > 1:
            several += 1
            _sees_the_highest(surv.Weibull, data, every)
    assert several >= 2


@pytest.mark.parametrize(
    "x, c, n, peaks",
    [
        ([10, 11, 33.3, 64.3], [0] * 4, [1, 66, 138, 21], 2),
        (
            # (each just before the age of a unit still running)
            [10.181100268, 10.13252981, 10.103915733, 7.40014956725]
            + [13.8021217391, 15.9687957282, 10.5709704519, 18.2533957684] * 2,
            [1] * 4 + [0] * 4 + [1] * 4,
            [6] * 4 + [1] * 4 + [5] * 4,
            3,
        ),
    ],
)
def test_the_look_sees_the_highest_peak_of_a_loglogistic(x, c, n, peaks):
    data = surv.SurpyvalData(x, c=c, n=n)
    every = highest_peak(surv.LogLogistic, data)
    assert every.peaks == peaks
    _sees_the_highest(surv.LogLogistic, data, every)
    model = surv.LogLogistic.fit(x, c=c, n=n, offset=True)
    # (the same peak: the others are 2.8 and more away. A search stops within
    # 1e-9 of its height, which is some 1e-4 of the offset)
    assert model.gamma == pytest.approx(every.gamma, abs=1e-2)
    assert -model.neg_ll() == pytest.approx(every.log_likelihood, abs=1e-6)


@pytest.mark.parametrize("dist", [surv.Weibull, surv.LogLogistic])
def test_one_peak_is_left_as_it_is(dist):
    """The fit's own peak is not taken for another."""
    x = 10 + 5 * np.random.default_rng(3).weibull(1.8, 60)
    data = surv.SurpyvalData(x)
    every = highest_peak(dist, data)
    assert every.peaks == 1
    below = every.log_likelihood - 1e-3
    assert higher_offset_peak(dist, data, every.gamma, below) is None


def test_intervals_are_looked_at_too():
    """Inspection data: the look's slope is that of the full count's."""
    data = surv.SurpyvalData(
        x=[[10, 12], [12, 16], [16, 20], [20, 26], [11, 11]],
        c=[2, 2, 2, 2, 0],
        n=[3, 9, 12, 5, 1],
    )
    every = highest_peak(surv.Weibull, data)
    assert every is not None and every.peaks
    found = higher_offset_peak(surv.Weibull, data, -1e6, -np.inf)
    assert found.gamma == pytest.approx(every.gamma, abs=1e-8)
