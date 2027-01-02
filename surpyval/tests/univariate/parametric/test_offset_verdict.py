"""Offset data proven to leave the likelihood no peak are refused, and a fit
that has one is checked against it (``fitters.offset_verdict``)."""

import warnings

import numpy as np
import pytest

import surpyval as surv
from surpyval.univariate.parametric.fitters.offset_verdict import (
    offset_verdict,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway

FALLING = [55, 60, 70, 80, 95, 120, 140]


@pytest.mark.parametrize("name", ["Weibull", "Gamma", "LogLogistic"])
def test_data_without_a_peak_are_refused(name):
    dist = getattr(surv, name)
    with pytest.raises(NoFiniteMaximumError) as refused:
        dist.fit(FALLING, offset=True)
    said = str(refused.value)
    assert "proven to have no peak" in said and "(55)" in said
    assert "how='MPS'" in said and "fixed={'gamma': value}" in said
    # What it says to do can be done
    assert dist.fit(FALLING, offset=True, fixed={"gamma": 40.0}).gamma == 40
    with fit_anyway(), pytest.warns(UserWarning, match="No finite maximum"):
        model = dist.fit(FALLING, offset=True)
    assert model.maximum == "no finite maximum"


def test_a_refusal_is_of_the_family_that_was_asked_for():
    # An Exponential with an offset is compared with too, and its own fit
    # refuses these data by the count of the ages at which units failed: a
    # Weibull's refusal had that text, about an Exponential
    for x, c in (([5, 5, 7], [0, -1, 1]), ([5, 5, 5, 9], [0, 0, -1, 1])):
        for options in ({}, {"solve": True}):
            with pytest.raises(NoFiniteMaximumError) as refused:
                surv.Weibull.fit(x, c=c, offset=True, **options)
            said = str(refused.value)
            assert said.startswith("The Weibull likelihood has no maximum")
            assert "proven to have no peak" in said and "how='MPS'" in said


def test_a_tail_to_the_left_is_sent_to_the_limit():
    x = [1, 14, 17, 18, 19, 19.5, 20, 20.2]
    for dist in (surv.LogNormal, surv.Gamma):
        with pytest.raises(NoFiniteMaximumError, match="Fit a Normal") as e:
            dist.fit(x, offset=True)
        assert "surpyval.Normal.fit(" in str(e.value)
        assert "import fit_anyway" in str(e.value)
        # The bounds it names are there, measured from the limit
        with fit_anyway(), pytest.warns(UserWarning, match="No finite"):
            model = dist.fit(x, offset=True)
        low, high = np.ravel(model.quantile_cb(0.5, method="lr"))
        assert low < surv.Normal.fit(x).qf(0.5) < high


@pytest.mark.parametrize(
    "name", ["Weibull", "LogNormal", "LogLogistic", "Gamma"]
)
def test_only_data_without_a_peak_are_refused(name):
    """The refusals and the peaks of a scan of the offset, on small samples
    with ties, at the first failure too."""
    dist = getattr(surv, name)
    rng = np.random.default_rng(1226)
    refused = fitted = 0
    for _ in range(14):
        n = int(rng.integers(6, 25))
        x = np.round(rng.weibull(rng.choice([1.2, 2.5]), n) * 8) + 3
        if np.unique(x).size < 4:
            continue
        data = surv.SurpyvalData(x)
        gaps = np.geomspace(40.0, 1e-3, 40) * np.ptp(x)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            values = [-dist.fit(x - x.min() + gap)._neg_ll for gap in gaps]
            try:
                model = dist.fit(x, offset=True)
            except NoFiniteMaximumError as error:
                assert "proven to have no peak" in str(error)
                refused += 1
                rises = np.diff(values) > 1e-6
                falls = np.diff(values) < -1e-6
                # (never up and then down)
                if rises.any() and falls.any():
                    assert np.flatnonzero(falls).max() < (
                        np.flatnonzero(rises).min()
                    )
                continue
        fitted += 1
        known = offset_verdict(dist, data)
        assert known is None or known.peaks
        check = model.maximum_check()
        if check.status == "peak":
            assert check.distance < 0.01
            assert check.region == "with the offset before the first failure"
    assert refused and fitted


def test_the_count_does_not_refuse_data_with_a_peak():
    """Two failures at known ages, and a third located by an age."""
    rows = {
        "x": [3, 8, 6, 12, 16],
        "c": [0, 0, 1, 1, -1],
        "n": [1, 7, 5, 4, 5],
    }
    known = offset_verdict(surv.LogLogistic, surv.SurpyvalData(**rows))
    assert known.peaks == 1
    model = surv.LogLogistic.fit(**rows, offset=True)
    assert model.maximum_check().status == "peak"


def test_a_check_says_what_it_does_not_cover():
    x = [12, 15, 17, 18, 20, 21, 22, 25, 26, 30, 35]
    model = surv.Weibull.fit(x, offset=True, fixed={"beta": 2.0})
    assert "every parameter free" in model.maximum_check().why
    # Beside the peak it is not at it
    model = surv.Weibull.fit(x, offset=True)
    model.params = np.asarray(model.params) * [1.0, 1.05]
    assert model.maximum_check().status in ("beaten", "none")


def test_a_sample_on_each_side_of_the_condition():
    """Those that the proof record names."""
    rest = [15, 17, 18, 20, 21, 22, 25, 26, 30]
    model = surv.Weibull.fit([14.197, *rest], offset=True)
    assert model.maximum_check().status == "peak"
    with pytest.raises(NoFiniteMaximumError, match="no peak"):
        surv.Weibull.fit([14.198, *rest], offset=True)
