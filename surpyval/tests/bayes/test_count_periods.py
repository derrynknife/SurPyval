"""``count`` of the Bayesian recurrent-event fits, for one period and for
several at once (``surpyval/recurrent/_counts.py``)."""

import numpy as np
import pytest
from scipy import stats

import surpyval as sp
from surpyval.recurrent import (
    ARA,
    HPP,
    CauseSpecificNHPP,
    CrowAMSAA,
    GoelOkumoto,
    ProportionalIntensityNHPP,
)
from surpyval.recurrent.bayes import CountPrediction

X = [15, 42, 60, 98, 130, 171, 205, 260, 310, 345, 390, 400]
C = [0] * 11 + [1]
K = np.arange(-1, 12)
P = np.array([0.05, 0.5, 0.95])
MEMBERS = ("mean", "pmf", "cdf", "quantile", "interval")


def _crow():
    priors = {"beta": sp.prior.around(0.7, between=(0.4, 1.2))}
    return CrowAMSAA.fit_bayes(X, c=C, priors=priors).count


def _hpp():
    priors = {"lambda": sp.Gamma.from_params([2.0, 100.0])}
    return HPP.fit_bayes(X, c=C, priors=priors).count


def _regression():
    model = ProportionalIntensityNHPP.fit_bayes(
        [15, 60, 130, 200, 290, 400, 10, 30, 55, 120, 260, 400],
        [[0.0]] * 6 + [[1.0]] * 6,
        [1] * 6 + [2] * 6,
        [0] * 5 + [1] + [0] * 5 + [1],
        baseline=CrowAMSAA,
        method="laplace",
    )
    return lambda *a, **kw: model.count([1.0], *a, **kw)


def _causes(event):
    causes = ["a", "b", "a", "a", "b", "a", "b", "a", "a", "b", "a", None]
    model = CauseSpecificNHPP.fit_bayes(X, c=C, e=causes)
    return lambda *a, **kw: model.count(event, *a, **kw)


MAKERS = {
    "CrowAMSAA": _crow,
    "HPP": _hpp,
    "regression": _regression,
    "one cause": lambda: _causes("a"),
    "every cause": lambda: _causes(None),
}


@pytest.fixture(scope="module", params=MAKERS)
def count(request):
    return MAKERS[request.param]()


@pytest.fixture(scope="module")
def renewal():
    return ARA.fit_bayes(
        [3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60],
        [1] * 6 + [2] * 5,
        c=[0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
        m=2,
    )


def answers(result):
    return (
        result.mean,
        result.pmf(K),
        result.cdf(K),
        result.quantile(P),
        result.interval(0.1),
    )


def test_an_array_of_periods_is_the_separate_calls(count):
    # Unsorted, with a repeat
    lengths = np.array([100.0, 50.0, 200.0, 50.0])
    several = count(duration=lengths, systems=2)
    assert several.mean.shape == (4,)
    assert several.interval(0.1).shape == (4, 2)
    for at, length in enumerate(lengths):
        alone = count(duration=length, systems=2)
        assert type(alone.mean) is float
        assert type(alone.interval()) is tuple
        for name, a, b in zip(MEMBERS, answers(several), answers(alone)):
            assert np.array_equal(a[at], b), (name, length)


def test_starts_and_ends_are_broadcast(count):
    start = np.array([[0.0], [400.0]])
    end = np.array([450.0, 500.0, 600.0])
    grid = count(start, end)
    assert grid.start.shape == grid.end.shape == grid.mean.shape == (2, 3)
    assert grid.pmf([[0, 1]]).shape == (2, 3, 1, 2)
    assert grid.pmf(0).shape == grid.quantile(0.5).shape == (2, 3)
    assert grid.interval().shape == (2, 3, 2)
    assert grid.mean[1, 2] == count(400.0, 600.0).mean
    assert np.array_equal(grid.pmf(K)[0, 1], count(0.0, 500.0).pmf(K))
    # One start for several lengths, and one length from several starts
    assert np.allclose(count(100.0, duration=[10.0, 20.0]).end, [110.0, 120.0])
    assert np.allclose(count([0.0, 50.0], duration=10.0).end, [10.0, 60.0])


def test_one_element_and_empty_arrays(count):
    one = count(duration=[100.0])
    assert one.mean.shape == (1,) and one.interval().shape == (1, 2)
    assert one.mean[0] == count(duration=100.0).mean
    none = count(duration=[])
    assert none.mean.shape == (0,) and none.pmf(K).shape == (0, K.size)
    assert none.interval().shape == (0, 2)


def test_period_refusals(count):
    for bad in (0.0, -5.0, np.nan):
        with pytest.raises(ValueError, match="must end after it starts"):
            count(duration=bad)
        with pytest.raises(ValueError, match="1 of the 2 do not"):
            count(duration=[10.0, bad])
    with pytest.raises(ValueError, match="end or its duration"):
        count(end=500.0, duration=[10.0])
    with pytest.raises(ValueError, match="end or its duration"):
        count()
    with pytest.raises(ValueError, match="do not pair up"):
        count([0.0, 1.0], [500.0, 600.0, 700.0])
    with pytest.raises(ValueError, match="must be numbers"):
        count(duration="long")
    # (the cause-specific total had no check: a mean of -2 events)
    for bad in (0, -1, np.nan):
        with pytest.raises(ValueError, match="systems must be positive"):
            count(duration=10.0, systems=bad)


def test_a_period_without_end():
    # These processes expect events for ever
    for make in (_crow, _hpp):
        with pytest.raises(ValueError, match="is infinite"):
            make()(duration=np.inf)
    # A finite number of faults: how many are left
    priors = {
        "a": sp.prior.around(12, between=(9, 20)),
        "b": sp.prior.around(0.02, between=(0.01, 0.04)),
    }
    model = GoelOkumoto.fit_bayes(
        [3, 8, 14, 21, 30, 41, 55, 72, 95, 130, 200],
        c=[0] * 10 + [1],
        priors=priors,
    )
    left = model.count(end=[300.0, np.inf])
    assert 0 < left.mean[0] < left.mean[1] < 10


def test_posterior_points_of_no_weight_with_a_far_mean():
    # Seen on a long projection: one point of weight 2e-15 overflowed, and
    # the count was an OverflowError
    means = np.array([[2.0, 3.0], [4.0, 5.0], [np.inf, 1e12]])
    weights = np.array([0.5, 0.5, 2e-15])
    found = CountPrediction(means, weights, np.zeros(2), np.ones(2), 1.0)
    assert np.allclose(found.mean, [3.0, 4.0])
    expected = CountPrediction(
        means[:2], weights[:2], np.zeros(2), np.ones(2), 1.0
    )
    assert np.allclose(found.pmf(K), expected.pmf(K))
    with pytest.raises(ValueError, match="is infinite"):
        CountPrediction(means[:, 0], np.ones(3), 0.0, 1.0, 1.0)


def test_several_periods_print_a_line_each(count):
    text = repr(count(duration=np.arange(1.0, 14.0) * 10))
    lines = text.splitlines()
    assert lines[0] == "Predicted events in 13 periods:"
    assert len(lines) == 12 and lines[-1] == "  ... and 3 more"
    assert all("90% predictive interval" in line for line in lines[1:-1])


@pytest.mark.parametrize("mean", [1e3, 1e5, 1e6])
def test_quantiles_of_a_large_count(mean):
    count = CountPrediction(np.array([mean]), np.ones(1), 0.0, 1.0, 1.0)
    exact = stats.poisson(mean)
    p = [1e-6, 0.025, 0.05, 0.5, 0.95, 0.975, 0.9999]
    assert np.array_equal(count.quantile(p), exact.ppf(p))
    assert count.interval() == tuple(exact.ppf([0.025, 0.975]))
    assert count.interval(0.01) == tuple(exact.ppf([0.005, 0.995]))
    k = np.arange(int(1.2 * mean))
    assert count.pmf(k).sum() == pytest.approx(1.0, abs=1e-8)
    assert count.pmf(10 * mean) == 0.0 and count.cdf(10 * mean) == 1.0


def test_quantiles_of_a_large_closed_form_count():
    # Half an event's worth of data, and a long period: a wide count
    priors = {"lambda": sp.Gamma.from_params([0.5, 100.0])}
    count = HPP.fit_bayes([100.0], c=[1], priors=priors).count(duration=1e5)
    exact = stats.nbinom(0.5, 1 / (1e5 / 200.0 + 1))
    p = [0.025, 0.5, 0.95, 0.975, 0.995]
    assert np.array_equal(count.quantile(p), exact.ppf(p))


def test_periods_are_not_covariate_sets():
    model = ProportionalIntensityNHPP.fit_bayes(
        [15, 60, 130, 200, 290, 400, 10, 30, 55, 120, 260, 400],
        [[0.0]] * 6 + [[1.0]] * 6,
        [1] * 6 + [2] * 6,
        [0] * 5 + [1] + [0] * 5 + [1],
        baseline=CrowAMSAA,
        method="laplace",
    )
    # Two periods for one set; two sets are refused, with two periods too
    two = model.count([1.0], duration=[50.0, 100.0])
    assert two.mean.shape == (2,)
    assert two.mean[0] == model.count([1.0], duration=50.0).mean
    for duration in (50.0, [50.0, 100.0]):
        with pytest.raises(ValueError, match="Call once for each covariate"):
            model.count([[0.0], [1.0]], duration=duration)


# -- the simulated count ----------------------------------------------------


def test_renewal_periods_come_from_the_same_futures(renewal):
    lengths = np.array([10.0, 40.0, 5.0, 10.0])
    size = {"draws": 400, "items": 25}
    several = renewal.count(lengths, **size)
    assert several.mean.shape == several.sd.shape == (4,)
    assert several.unit_means.shape == (4, 2)
    assert several.units == 2 and several.draws == 400
    assert several.replicates == 10_000
    assert np.allclose(several.unit_means.sum(axis=1), several.mean)
    assert several.mean[0] == several.mean[3]
    # Longer periods never have fewer: no Monte Carlo crossing
    order = np.argsort(lengths, kind="stable")
    assert np.all(np.diff(several.mean[order]) >= 0)
    assert np.all(np.diff(several.cdf(K)[order], axis=0) <= 1e-12)
    # The longest is its own call's, exactly; the others agree within the
    # Monte Carlo error of the two
    for at, length in enumerate(lengths):
        alone = renewal.count(length, **size)
        if length == lengths.max():
            assert alone.mean == several.mean[at]
            assert np.array_equal(alone.pmf(K), several.pmf(K)[at])
        error = np.hypot(alone.mean_se, several.mean_se[at])
        assert abs(alone.mean - several.mean[at]) < 4 * error


def test_renewal_scalar_types_and_refusals(renewal):
    one = renewal.count(10.0, draws=20, items=5)
    for value in (one.mean, one.sd, one.mean_se, one.duration):
        assert type(value) is float
    assert one.unit_means.shape == (2,) and type(one.interval()) is tuple
    several = renewal.count([[10.0, 20.0]], draws=20, items=5)
    assert several.mean.shape == (1, 2)
    assert several.unit_means.shape == (1, 2, 2)
    assert "2 periods" in repr(several) and "20 posterior" in repr(several)
    empty = renewal.count([], draws=20, items=5)
    assert empty.mean.shape == (0,) and empty.units == 2
    for bad in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="duration must be a positive"):
            renewal.count(bad)
        with pytest.raises(ValueError, match="1 of the 2 are not"):
            renewal.count([5.0, bad])
