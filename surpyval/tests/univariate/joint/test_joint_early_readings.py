"""Marker readings from before a unit came under observation: a reading at
the factory of a pump whose record starts when monitoring was installed.

Given that it reached its entry, the likelihood of a unit has the same form
whenever its readings were taken. The reference is a dense grid's."""

import numpy as np
import pytest

from surpyval import (
    ItemLifetime,
    JointPH,
    SurpyvalData,
    Weibull,
    WeibullJointPH,
)
from surpyval.degradation import LinearPath
from surpyval.tests._helpers import no_warnings, quietly
from surpyval.tests.univariate.joint import _multi_fleet
from surpyval.tests.univariate.joint.test_joint_extensions import (
    KINDS,
    _brute_force_neg_ll,
    _split,
)
from surpyval.univariate.joint.joint_ph import search_space


def test_the_likelihood_is_a_dense_grid_integral():
    # Of every kind of item, those that entered at 100 and 60 read before too
    markers = list(KINDS["markers"])
    markers[4] = {0: 2.7, 50: 3.1, **markers[4]}
    markers[6] = {10: 2.9, **markers[6]}
    data = {**KINDS, "markers": markers}
    model = _split(90.0)
    f, u, _ = search_space(model, **data)
    with np.errstate(divide="ignore"):
        brute = _brute_force_neg_ll(model, data)
        without = _brute_force_neg_ll(model, KINDS)
    assert float(f(u)) == pytest.approx(brute, abs=2e-4)
    assert abs(brute - without) > 0.1


def _units(n=120, seed=5):
    """``n`` units read every 100 days from new, that entered at a random age
    of 100 to 600."""
    rng = np.random.default_rng(seed)
    s = np.arange(0.0, 1501.0)
    items = []
    while len(items) < n:
        level = 3.0 + 0.5 * rng.standard_normal()
        slope = (2.5 + 1.2 * rng.standard_normal()) / 1000.0
        hazard = 1.5 / 1300.0 * np.sqrt(np.maximum(s, 0.5) / 1300.0)
        H = np.cumsum(hazard * np.exp(1.1 * (level - 3.0 + slope * s)))
        life = float(np.interp(rng.exponential(), H, s, right=1500.0))
        end = min(life, 1000.0)
        ages = np.arange(0.0, end, 100.0)
        read = level + slope * ages + 0.3 * rng.standard_normal(ages.size)
        entry = float(rng.uniform(100.0, 600.0))
        if end > entry:
            outcome = "observed" if life < 1000.0 else "right_censored"
            items.append(
                ItemLifetime(
                    len(items),
                    **{outcome: end},
                    left_truncation=entry,
                    markers=dict(zip(ages.tolist(), read.tolist())),
                )
            )
    return items


def test_they_tell_the_level_more_closely():
    items = _units()
    later = [
        item.clone(
            markers={
                age: value
                for age, value in item.markers.items()
                if age >= item.left_truncation
            }
        )
        for item in items
    ]
    fits = [
        no_warnings(
            WeibullJointPH.fit,
            SurpyvalData.from_items(some),
            marker_reference=3.0,
        )
        for some in (items, later)
    ]
    every, after = (
        dict(zip(fit.parameter_names, fit.standard_errors())) for fit in fits
    )
    assert every["a"] < 0.6 * after["a"]
    assert every["sd_a"] < 0.6 * after["sd_a"]
    truth = dict(a=3.0, b=0.0025, sd_a=0.5, sd_b=0.0012, marker_effect=1.1)
    estimates = dict(zip(fits[0].parameter_names, fits[0].params))
    for name, value in truth.items():
        assert abs(estimates[name] - value) < 3.0 * every[name], name


def test_several_markers_take_them_too():
    x, c, markers, _ = _multi_fleet.simulate(n=15, seed=0)
    entry = np.where(np.arange(len(x)) % 2, 0.4 * np.asarray(x), 0.0)
    fitter = JointPH(
        Weibull,
        {"vibration": LinearPath, "temperature": LinearPath},
        random_effects="diagonal",
    )
    model = quietly(fitter.fit, x, c=c, tl=entry, markers=markers)
    n_read = sum(len(v) for one in markers for v in one.values())
    assert sum(np.atleast_1d(model.n_readings).tolist()) == n_read


def test_a_reading_before_age_0_is_still_refused():
    for entry in (None, 20.0):
        with pytest.raises(ValueError, match=r"starts \(age 0\)"):
            ItemLifetime(
                "A", right_censored=90, left_truncation=entry, markers={-1: 2}
            )


def test_a_reshape_keeps_them_where_the_entry_stays():
    markers = {0.0: 1.0, 5.0: 1.2, 30.0: 1.5, 80.0: 2.0}
    item = ItemLifetime(
        "A", right_censored=90, left_truncation=20, markers=markers
    )
    assert item.markers == markers
    data = SurpyvalData.from_items([item])
    early = {0.0: 1.0, 5.0: 1.2, 30.0: 1.5}
    # the end moves, the entry does not
    assert data.censor_at(50).markers == {"A": early}
    assert data.enter_at(20).markers == {"A": markers}
    # as if observed only from 25
    assert data.enter_at(25).markers == {"A": {30.0: 1.5, 80.0: 2.0}}
    wear = {"wear": {"A": markers}}
    named = SurpyvalData([90], c=[1], tl=[20], i=["A"], m=wear)
    assert named.m.for_unit("A") == {"wear": markers}
    assert named.censor_at(50).m.for_unit("A") == {"wear": early}
    entered = named.enter_at(25).m.for_unit("A")
    assert entered == {"wear": {30.0: 1.5, 80.0: 2.0}}
