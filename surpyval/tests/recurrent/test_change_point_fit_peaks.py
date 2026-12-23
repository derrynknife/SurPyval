"""A ``ChangePoint`` fit whose likelihood has two peaks, or is 0 where the
least-squares curve it starts from is."""

import warnings

import numpy as np
import pytest
from scipy.special import gammaln

from surpyval.recurrent import ChangePoint, CoxLewis, RayleighDefects


def _counts(tau, counts):
    edges = [0.0, *sorted([15.0, tau, 30.0, 45.0, 60.0])]
    periods = [list(pair) for pair in zip(edges[:-1], edges[1:])]
    return np.array(edges), periods, np.array(counts)


def _cox_lewis(edges, tau, counts, alpha, beta, ratio):
    """The log-likelihood of counts in periods, written out."""
    clock = np.where(edges > tau, tau + ratio * (edges - tau), edges)
    expected = np.diff(np.exp(alpha) * np.expm1(beta * clock) / beta)
    return np.sum(counts * np.log(expected) - expected - gammaln(counts + 1))


@pytest.mark.parametrize(
    "tau, counts, better, before",
    [
        # (a rate that falls, faster after tau, where one that rises and
        # slows down is more likely)
        (21.2, [5, 6, 4, 1, 1], (-1.9102, 0.1038, 0.0891), -10.86189),
        # (the least-squares curve levels off before the last failures, so
        # that they cannot happen)
        (25.9, [13, 3, 0, 2, 3], (0.0151, -0.0387, 0.4615), -np.inf),
    ],
)
def test_the_fit_is_at_the_higher_peak(tau, counts, better, before):
    edges, periods, counts = _counts(tau, counts)
    there = _cox_lewis(edges, tau, counts, *better)
    assert there > before + 0.4
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = ChangePoint(CoxLewis, tau=tau).fit(
            periods, c=[2] * 5, n=counts.tolist()
        )
    assert model.maximum == "verified"
    assert model.log_likelihood == pytest.approx(there, abs=1e-5)
    assert model.log_likelihood >= there
    np.testing.assert_allclose(model.params, better, atol=2e-3)


def test_a_fit_at_the_greatest_peak_does_not_move(monkeypatch):
    from surpyval.recurrent.parametric import _change_point_region

    x = [4.2, 9.9, 13.0, 18.4, 22.7, 25.1, 31.6, 40.2, 51.3, 60.0]
    ask = {"c": [0] * 9 + [1]}
    model = ChangePoint(RayleighDefects, tau=20.0).fit(x, **ask)
    monkeypatch.setattr(_change_point_region, "best_on_grid", lambda *a: None)
    alone = ChangePoint(RayleighDefects, tau=20.0).fit(x, **ask)
    np.testing.assert_array_equal(model.params, alone.params)


def test_the_grid_has_the_likelihood_of_the_model():
    from surpyval.recurrent.parametric._change_point_region import (
        best_on_grid,
    )
    from surpyval.utils.model_data import event_data

    edges, periods, counts = _counts(21.2, [5, 6, 4, 1, 1])
    fitter = ChangePoint(CoxLewis, tau=21.2)
    model = fitter.fit(periods, c=[2] * 5, n=counts.tolist())
    value, params = best_on_grid(fitter, event_data(model))
    assert value == pytest.approx(
        _cox_lewis(edges, 21.2, counts, *params), abs=1e-9
    )
    assert value < model.log_likelihood
