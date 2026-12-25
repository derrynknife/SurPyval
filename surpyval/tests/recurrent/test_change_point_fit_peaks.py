"""A ``ChangePoint`` fit whose likelihood has two peaks, or is 0 where the
least-squares curve it starts from is."""

import warnings

import numpy as np
import pytest
from scipy.special import gammaln

from surpyval.recurrent import (
    ChangePoint,
    CoxLewis,
    RayleighDefects,
    YamadaDelayedS,
)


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
    assert model.maximum == "not proven"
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


@pytest.mark.parametrize(
    "base, tau, edges, counts, better, peak, before",
    [
        (
            CoxLewis,
            35.583106,
            [0, 20, 35.583106, 40, 60],
            [14, 6, 1, 1],
            (0.0098, -0.0373, 0.3846),
            -6.5066,
            -6.5972,
        ),
        (
            YamadaDelayedS,
            447.898402,
            [0, 200, 400, 447.898402, 600],
            [7, 15, 1, 3],
            (43.83, 0.003926, 0.3991),
            -7.6925,
            -9.1898,
        ),
    ],
)
def test_the_higher_peak_is_not_lost_again(
    base, tau, edges, counts, better, peak, before
):
    # The grid had the higher peak, and the fit from there followed the
    # least-squares curve back to the lower one (at ``before``).
    model = ChangePoint(base, tau=tau).fit(
        [list(pair) for pair in zip(edges[:-1], edges[1:])],
        c=[2] * 4,
        n=counts,
    )
    assert peak > before + 0.05
    assert model.log_likelihood == pytest.approx(peak, abs=1e-3)
    np.testing.assert_allclose(model.params, better, rtol=2e-2)


def test_an_inflection_s_is_climbed_from_the_best_places():
    # The fit stopped on the level stretch next to b of 0, at "a verified
    # maximum" 0.020 below this peak, and the likelihood-ratio bound on
    # cif(40) was 4.4885 to 15.807, with no warning. The peak and the ends
    # are those of a separate search from many places.
    from surpyval.recurrent import InflectionS

    times = [6.47, 7.11, 14.22, 18.23, 27.38, 29.3, 29.46, 39.73, 42.82]
    times += [44.27, 45.61, 46.38, 48.32, 53.94, 57.39, 60.0]
    model = ChangePoint(InflectionS, tau=25.0).fit(times, c=[0] * 15 + [1])
    assert model.maximum == "not proven"
    assert -model._neg_ll(np.array(model.params)) == pytest.approx(
        -35.0421885, abs=1e-6
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = np.ravel(model.cif_cb(40.0, method="lr"))
    np.testing.assert_allclose(out, [4.48851, 15.76442], rtol=1e-4)
