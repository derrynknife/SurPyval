"""A fit with a limited share, and a cure regression that starts from one, on
units found failed or still running, seen through windows: where a search on
which a parameter ran off is more likely than an answer that passed its checks,
that is said, and a law run off or gathered at one time is no start."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric.optimised_fit import _kept_below

#: Every fourth unit is still running, the others were found failed
INF = np.inf
STATE = [1, -1, -1, -1] * 6

#: ``x``, ``Z``, the entry ages and the log-likelihood that is reached from
#: the start in the latency's own fit
# fmt: off
CURES = {
    "LogNormal, left one": (
        sp.LogNormal,
        [13.0, 9.1, 8.3, 8.4, 6.0, 3.8, 6.9, 5.9, 6.9, 7.8, 4.3,
            6.5, 8.4, 3.1, 16.7, 12.0, 8.6, 5.7, 6.3, 10.2, 3.7,
            15.5, 7.3, 21.5],
        [-0.3, -1.2, -0.5, 0.6, 0.4, -0.5, -0.1, 0.3, 0.6, -0.7,
            -0.4, 0.3, -1.0, 0.7, -0.9, 0.8, -1.2, -0.5, 0.2, 0.1,
            1.3, -1.3, 0.7, 0.9],
        0.4,
        -11.39583,
    ),
    "LogNormal, left own": (
        sp.LogNormal,
        [13.0, 9.1, 8.3, 8.4, 6.0, 3.8, 6.9, 5.9, 6.9, 7.8, 4.3,
            6.5, 8.4, 3.1, 16.7, 12.0, 8.6, 5.7, 6.3, 10.2, 3.7,
            15.5, 7.3, 21.5],
        [-0.3, -1.2, -0.5, 0.6, 0.4, -0.5, -0.1, 0.3, 0.6, -0.7,
            -0.4, 0.3, -1.0, 0.7, -0.9, 0.8, -1.2, -0.5, 0.2, 0.1,
            1.3, -1.3, 0.7, 0.9],
        [1.1, 0.8, 0.7, 0.7, 0.5, 0.2, 0.5, 0.4, 0.5, 0.6, 0.3,
            0.5, 0.7, 0.2, 1.5, 1.0, 0.7, 0.4, 0.5, 0.9, 0.2, 1.4,
            0.6, 2.0],
        -12.86974,
    ),
    "Gamma, left some": (
        sp.Gamma,
        [1.9, 7.4, 5.1, 14.6, 7.0, 13.0, 11.6, 7.8, 7.4, 8.7, 14.3,
            12.7, 8.6, 11.0, 6.0, 6.2, 4.9, 5.7, 19.5, 3.2, 9.7,
            13.3, 16.1, 11.0],
        [0.9, 0.5, 0.7, -0.3, -0.8, 1.5, 1.2, 0.0, 0.4, -0.0, -1.0,
            2.3, 0.6, 0.5, 1.5, 0.1, 0.4, 0.3, -0.7, -2.2, 0.9,
            -0.5, 1.5, -0.6],
        [-INF, 0.6, 0.4, 1.3, -INF, 1.1, 1.0, 0.6, -INF, 0.7, 1.3,
            1.1, -INF, 0.9, 0.4, 0.5, -INF, 0.4, 1.8, 0.2, -INF,
            1.2, 1.5, 1.0],
        -11.48269,
    ),
    "LogLogistic, left own": (
        sp.LogLogistic,
        [3.6, 4.8, 12.8, 6.5, 4.4, 19.9, 4.0, 4.6, 16.5, 9.3, 8.2,
            7.1, 14.8, 18.6, 23.5, 4.4, 9.7, 10.7, 15.1, 14.6,
            10.0, 10.3, 2.6, 5.4],
        [0.5, 1.1, 0.5, 0.6, -0.6, -1.1, -0.2, 0.8, 2.9, 0.2, 0.3,
            -1.1, -0.8, -2.2, 0.0, -1.8, -0.2, -0.8, -0.5, -0.1,
            -0.1, 2.8, 1.1, 0.9],
        [0.2, 0.3, 1.1, 0.5, 0.3, 1.8, 0.3, 0.3, 1.5, 0.8, 0.7,
            0.6, 1.3, 1.7, 2.2, 0.3, 0.8, 0.9, 1.4, 1.3, 0.9, 0.9,
            0.1, 0.4],
        -11.91159,
    ),
    "Weibull, left own": (
        sp.Weibull,
        [5.6, 15.4, 4.9, 9.0, 4.1, 2.5, 6.3, 17.0, 8.2, 9.6, 9.3,
            10.1, 3.7, 3.7, 16.4, 4.0, 4.1, 3.4, 6.6, 1.9, 9.9,
            7.7, 3.8, 5.2],
        [1.0, -0.3, 1.0, 0.7, 1.1, -1.2, -0.2, 1.8, 1.1, -0.8,
            -1.1, 0.0, 0.2, 0.1, 0.1, 0.7, -0.5, -0.9, 1.0, -0.6,
            -0.7, 0.2, 1.4, 2.0],
        [0.4, 1.4, 0.3, 0.8, 0.3, 0.1, 0.5, 1.6, 0.7, 0.8, 0.8,
            0.9, 0.2, 0.2, 1.5, 0.3, 0.3, 0.2, 0.5, 0.0, 0.8, 0.6,
            0.2, 0.4],
        -12.96439,
    ),
}
GOMPERTZ = [
    4.4, 7.5, 26.3, 3.1, 7.1, 3.2, 11.0, 7.7, 13.2, 7.9, 4.8, 27.3, 10.3,
    13.0, 6.4, 14.7, 7.8, 2.6, 8.3, 4.1, 0.6, 15.9, 13.8, 17.1,
]
ENTRY = [
    -INF, 0.6, 2.5, 0.2, -INF, 0.2, 1.0, 0.6, -INF, 0.6, 0.3, 2.6, -INF,
    1.1, 0.5, 1.3, -INF, 0.1, 0.7, 0.3, -INF, 1.4, 1.2, 1.6,
]
# fmt: on


def quietly(fit, *args, **kwargs):
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        return fit(*args, **kwargs), [str(w.message) for w in said]


@pytest.mark.parametrize("name", CURES)
def test_a_cure_fit_does_not_start_where_the_share_ran_off(name):
    """These were lower by 0.46 to 0.76: the start was a law with a limited
    share that one time explains."""
    latency, x, z, entry, reached = CURES[name]
    model, _ = quietly(
        sp.MixtureCure(latency).fit, x, np.c_[z], c=STATE, tl=entry
    )
    assert -model.neg_ll() > reached - 1e-3


def test_a_peak_below_a_search_that_ran_off_says_so():
    """It was "not proven", without a word, below the other search."""
    model, said = quietly(
        sp.Gompertz.fit, GOMPERTZ, c=STATE, tl=ENTRY, lfp=True
    )
    assert model.maximum == "local maximum"
    assert len(said) == 1 and said[0].startswith("A local maximum: ")
    assert "is higher where shape runs off" in said[0]
    assert "against -14.04451), with no maximum found there" in said[0]
    # (an ordinary peak: the fit without a share, which it is as good as)
    whole, _ = quietly(sp.Gompertz.fit, GOMPERTZ, c=STATE, tl=ENTRY)
    assert model.neg_ll() == pytest.approx(whole.neg_ll(), abs=1e-6)


def test_only_an_ordinary_peak_is_kept_below_one():
    model, _ = quietly(sp.Gompertz.fit, GOMPERTZ, c=STATE, tl=ENTRY, lfp=True)
    found = {
        "params": np.array(model.params),
        "lfp_p": model.lfp_p,
        "_neg_ll": model._neg_ll,
    }
    higher = {"_neg_ll": model._neg_ll - 2, "_runaway": ["shape"]}
    assert _kept_below(model, found, higher)
    assert found["_ran_off_above"] == (2 - model._neg_ll, ["shape"])
    # beside the peak the likelihood is no peak's: the more likely is kept
    beside = {**found, "params": found["params"] * [1.0, 1.2]}
    beside.pop("_ran_off_above")
    assert not _kept_below(model, beside, higher)
    # nor is a search that ran off and is less likely heard
    lower = {"_neg_ll": model._neg_ll + 1, "_runaway": ["shape"]}
    assert _kept_below(model, beside, lower) and "_ran_off_above" not in beside
