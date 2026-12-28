"""The likelihood-ratio bounds of the joint models by Newton's method
(``joint/_newton.py``), asked before the region's search: against the ends that
the search gave, and that what is not found is left to it."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.degradation import LinearPath
from surpyval.tests.conformance.registry_fixtures import (
    joint_causes_data,
    joint_data,
    joint_markers_data,
)
from surpyval.univariate.joint import _bounds, _newton

TWO = sp.JointPH(
    sp.Weibull,
    {"vibration": LinearPath, "temperature": LinearPath},
    varying={"vibration": ("a", "b"), "temperature": ("a",)},
)


def fitted(fitter, **data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitter.fit(**data)


@pytest.fixture(scope="module")
def model():
    return fitted(sp.WeibullJointPH, **joint_data())


@pytest.fixture
def no_search(monkeypatch):
    """The region's search is not to be asked."""

    def asked(*args, **kwargs):
        raise AssertionError("the region's search was asked")

    monkeypatch.setattr(_bounds, "profile_bounds", asked)


def test_the_ends_of_the_search(model, no_search):
    """To the 11 digits it gave, by some 1,900 likelihoods and 1,400 slopes."""
    ends = model.param_cb("marker_effect", method="lr")
    np.testing.assert_allclose(ends, [0.5575999996, 1.7030856018], atol=2e-9)
    upper = model.param_cb("sd_b", bound="upper", method="lr")
    np.testing.assert_allclose(upper, [0.0015110567410], rtol=1e-8)
    sf = model.cb([200.0], [0.5], method="lr")
    np.testing.assert_allclose(sf, [[0.86008825353, 0.97616734515]], rtol=1e-8)


def test_an_accelerated_model(no_search):
    aft = fitted(sp.WeibullJointAFT, **joint_data())
    lower = aft.param_cb("beta", bound="lower", method="lr")
    np.testing.assert_allclose(lower, [1.0784635158], rtol=1e-8)


def test_it_takes_few_likelihoods(model, monkeypatch, no_search):
    count, own = [0], _newton.Space.F

    def counted(self, z):
        count[0] += 1
        return own(self, z)

    monkeypatch.setattr(_newton.Space, "F", counted)
    model.param_cb("beta", method="lr")
    assert count[0] < 500


def late():
    data = joint_data()
    return dict(data, tl=np.where(data["x"] > 200, 100.0, 0.0))


def right_truncated():
    """A fifth of the items are there because they failed by the age 730."""
    data = joint_data()
    some = (data["c"] == 0) & (np.arange(len(data["c"])) % 5 == 0)
    return dict(data, tr=np.where(some, 730.0, np.inf))


def of_one_correlation():
    """15 items whose level and rate come out as multiples of each other."""
    rng = np.random.default_rng([20261228, 55, 10])
    b = rng.multivariate_normal([1, 0.3], [[0.25, 0.049], [0.049, 0.01]], 25)
    x = np.round(3 + 5 * rng.random(25), 2)
    markers = [
        {
            float(t): float(level + rate * t + rng.normal())
            for t in np.arange(0.0, end, 1.0)
        }
        for (level, rate), end in zip(b, x)
    ]
    return {"x": x, "c": (np.arange(25) % 4 == 0) * 1, "markers": markers}


@pytest.mark.parametrize(
    "fitter, data, name",
    [
        (sp.WeibullJointPH, late, "marker_effect"),
        (sp.WeibullJointPH, right_truncated, "beta"),
        (
            sp.JointPH(sp.Weibull, link="cumulative"),
            joint_data,
            "cumulative_effect",
        ),
        (TWO, joint_markers_data, None),
        (sp.WeibullJointPH, of_one_correlation, "marker_effect"),
        (sp.WeibullJointPH, joint_data, "sd_noise"),
        (sp.WeibullJointPH, joint_causes_data, None),
    ],
    ids=["late", "right", "area", "markers", "edge", "noise", "causes"],
)
def test_an_end_is_on_the_profile(fitter, data, name, no_search):
    """The likelihood at an end is at its level, and no other parameters
    beside those there have a higher one with the parameter held."""
    model = fitted(fitter, **data())
    names = model.parameter_names
    name = name or [p for p in names if p.endswith("marker_effect")][0]
    space = _newton._space(model, float(model.neg_ll()))
    at = _newton.Aim(space, int(np.sum(space.mask[: names.index(name)])), 1.0)
    value, z = _newton.end(space, at, 3.841458820694124)
    assert abs(space.F(z) - 3.841458820694124 / 2) < 1e-4
    rng = np.random.default_rng(1)
    along = at.slope(z)
    for _ in range(40):
        move = rng.normal(size=z.size)
        move -= along * (move @ along) / (along @ along)
        there = z + 0.05 * move / np.linalg.norm(move)
        # (held to first order, and brought back to the value)
        there -= along * (at(there) - at(z)) / (along @ along)
        assert space.F(there) > space.F(z) - 1e-7
    upper = model.param_cb(name, bound="upper", alpha_ci=0.025, method="lr")
    np.testing.assert_allclose(upper, [at.told(value)], rtol=1e-6)


def test_what_is_not_found_is_the_search_s(model, monkeypatch):
    """The search is run as if Newton had not been, with the same answer."""

    def none(*args):
        raise _newton.NotFound("asked not to")

    before = set(vars(model))
    monkeypatch.setattr(_newton, "end", none)
    found = model.param_cb("sd_noise", bound="upper", method="lr")
    alone = _bounds.profile_bounds(
        _bounds.region(model), "sd_noise", 0.05, "upper"
    )
    np.testing.assert_array_equal(found, alone)
    assert set(vars(model)) - before <= {"_lr_region", "_lr_newton"}


def test_a_fit_that_is_no_peak_is_left_to_the_search(model):
    other = fitted(sp.WeibullJointPH, **joint_data())
    other.maximum = "local maximum"
    with pytest.raises(_newton.NotFound, match="no peak"):
        _newton.bounds(other, "beta", 3.84, (1.0,), float(other.neg_ll()))
