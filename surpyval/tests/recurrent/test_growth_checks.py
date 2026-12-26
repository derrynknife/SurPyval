"""What ``maximum_exists`` and ``maximum_check()`` say of the growth models
(``recurrent/_maximum_checks.py``)."""

import copy
import warnings

import numpy as np
import pytest

from surpyval.recurrent import (
    CrowAMSAADiscrete,
    GoelOkumoto,
    InflectionS,
    LittlewoodVerrall,
    LloydLipow,
    RayleighDefects,
    YamadaDelayedS,
)
from surpyval.recurrent._maximum_checks import (
    gaps_check,
    intensity_check,
    stages_check,
)

TIMES = [1.0, 2.0, 3.0, 5.0, 8.0, 14.0, 30.0]
S_SHAPED = [5, 20, 30, 37, 42, 46, 50, 54, 59, 66, 76, 95]
TWO_PEAKS = dict(
    x=[[1, 3], [0, 5], [0, 5]],
    i=[1, 2, 3],
    c=[2] * 3,
    n=[2, 6, 3],
    tl=[1, 0, 0],
)


@pytest.mark.parametrize("dist", [YamadaDelayedS, RayleighDefects])
def test_a_second_curve_that_is_as_good_is_named(dist):
    model = dist.fit(**TWO_PEAKS)
    check = model.maximum_check()
    assert check.status == "proven"
    other = dist._as_good(model)
    assert f"{np.asarray(other)} are as good" in check.why
    assert not np.allclose(other, model.params, rtol=0.1)
    assert model._neg_ll(other) == pytest.approx(
        model._neg_ll(model.params), abs=1e-6
    )


def test_one_peak_names_no_other():
    model = YamadaDelayedS.fit(TIMES)
    assert "as good" not in model.maximum_check().why


@pytest.mark.parametrize("dist", [GoelOkumoto, YamadaDelayedS, InflectionS])
def test_parameters_that_are_not_the_best_are_beaten(dist):
    model = dist.fit(S_SHAPED if dist is InflectionS else TIMES)
    best = model._neg_ll(model.params)
    moved = copy.copy(model)
    moved.params = np.asarray(model.params) * 1.2
    check = intensity_check(moved)
    assert check.status == "beaten"
    assert model._neg_ll(check.params) < moved._neg_ll(moved.params)
    assert model._neg_ll(check.params) >= best - 1e-6


def test_right_truncated_data_are_not_judged():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = GoelOkumoto.fit([1.0, 1.5, 2.0, 4.0], i=[1, 2, 3, 4], tr=10.0)
    assert intensity_check(model).status == "not known"
    assert model.maximum_exists is None


def test_gaps_and_stages():
    times = LittlewoodVerrall.from_params([3.0, 10.0, 2.0]).random(
        40, random_state=1
    )
    gaps = LittlewoodVerrall.fit(times, gaps=True)
    assert gaps.maximum_exists is True
    assert gaps_check(gaps).status == "proven"
    stages = CrowAMSAADiscrete.fit([5, 3, 2, 1], [20, 20, 20, 20])
    assert stages.maximum_exists is True
    assert stages_check(stages).status == "proven"
    line = LloydLipow.fit([5, 3, 2, 1], [20, 20, 20, 20])
    assert line.maximum_exists is True
