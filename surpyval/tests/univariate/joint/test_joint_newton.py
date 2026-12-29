"""The likelihood-ratio bounds of the joint models by Newton's method
(``joint/_newton.py``), asked before the region's search: against the ends that
the search gave, and that what is not found is left to it."""

import warnings
from concurrent.futures import ThreadPoolExecutor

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


def test_the_effect_of_a_fading_exposure(no_search):
    """The profile of the effect, all else free, has half the deviance 1.9143
    at 0.01106 and 1.9395 at 0.01108, about the critical 1.9207, and does not
    come back: 24.7 at 0.02, 212 at 0.1, 269.8 without bound. The region's
    search went on for ever."""
    fading = sp.JointPH(
        sp.Weibull, link="cumulative", weight=("exponential", 180.0)
    )
    m = fitted(fading, **joint_data())
    upper = m.param_cb(
        "cumulative_effect", bound="upper", method="lr", alpha_ci=0.025
    )
    assert 0.01106 < upper[0] < 0.01108


def test_it_takes_few_likelihoods(model, monkeypatch, no_search):
    count, own = [0], _newton.Space.F

    def counted(self, z):
        count[0] += 1
        return own(self, z)

    monkeypatch.setattr(_newton.Space, "F", counted)
    model.param_cb("beta", method="lr")
    assert count[0] < 500


def test_two_threads_at_once(model, no_search):
    names = ["beta", "sd_b", "marker_effect", "sd_a"]

    def ends(name):
        return model.param_cb(name, method="lr")

    alone = [ends(name) for name in names]
    with ThreadPoolExecutor(4) as pool:
        together = list(pool.map(ends, names))
    np.testing.assert_allclose(together, alone, rtol=1e-8)


def _sample_1013(rng):
    """One of the random samples that the bounds were tried on."""
    n = int(rng.choice([15, 25, 40, 60]))
    effect = float(rng.choice([0, 0.4, 1.0, 1.6, -0.6]))
    rng.choice(3)  # (the unit of the ages, which came out as 1)
    unit = float(rng.choice([1e-2, 1.0, 100.0]))
    noise = float(rng.choice([0.2, 0.5, 1.0]))
    sd = float(rng.choice([0.02, 0.1, 0.2]))
    cov = float(rng.choice([-0.6, 0, 0.6])) * 0.5 * sd
    b = rng.multivariate_normal([1, 0.3], [[0.25, cov], [cov, sd * sd]], n)
    assert rng.random() < 0.5
    z = rng.integers(0, 2, n).astype(float)
    grid = np.linspace(0, 10, 2001)[1:]
    log_h = effect * (b[:, :1] + b[:, 1:] * grid - 2) + 0.5 * z[:, None]
    H = np.cumsum(0.03 * grid**0.8 * np.exp(log_h), 1) * grid[0]
    at = np.array(
        [np.searchsorted(h, e) for h, e in zip(H, rng.exponential(size=n))]
    )
    failed = at < grid.size
    x = np.where(failed, grid[np.minimum(at, grid.size - 1)], 10.0)
    every = float(rng.choice([1.0, 2.0]))
    markers = []
    for (level, rate), end in zip(b, x):
        t = np.arange(0, end + 1e-9, every)
        y = (level + rate * t + noise * rng.normal(size=t.size)) * unit
        markers.append(dict(zip(t.tolist(), y.tolist())))
    return x, (~failed).astype(int), z[:, None], markers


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


def test_a_bound_that_is_the_end_of_a_range(no_search):
    """The items' rates may all be the same, and then their correlation with
    the levels may be anything. The steps came to an end at -0.662, past which
    a smaller spread of the rates is as likely; the search gives -1 and 1."""
    rng = np.random.default_rng([20261228, 57])
    x = np.round(4 + 5 * rng.random(40), 2)
    level = rng.normal(2, 0.5, 40)
    rate = 0.3 + 0.05 * rng.normal(size=40)
    markers = [
        {
            float(t): float(a + b * t + 0.8 * rng.normal())
            for t in range(int(e))
        }
        for e, a, b in zip(x, level, rate)
    ]
    c = (np.arange(40) % 4 == 0) * 1
    model = fitted(sp.WeibullJointPH, x=x, c=c, markers=markers)
    assert model.param_cb("sd_b", method="lr")[0] == 0
    np.testing.assert_array_equal(
        model.param_cb("corr_a_b", method="lr"), [-1, 1]
    )


def test_a_place_that_leaves_the_edge(no_search):
    """The fit has a correlation of 1; at the noise's lower end the best has
    less. The steps stay on the edge there if nothing sends them off it, and
    gave 0.0056277."""
    rng = np.random.default_rng([20261228, 55, 1013])
    x, c, Z, markers = _sample_1013(rng)
    model = fitted(sp.WeibullJointPH, x=x, c=c, Z=Z, markers=markers)
    low = model.param_cb("sd_noise", alpha_ci=0.2, method="lr")[0]
    np.testing.assert_allclose(low, 0.0056255251, rtol=1e-7)


def test_a_region_that_goes_far_out_is_left_to_the_search(model):
    """Of 15 items at 99%, the steps came to an upper end of the marker's level
    at 2.0934 where the profile goes on to 2.1887, with the effect turned
    round, as the search finds (in 4 minutes). The region was twice as far out
    on one side as a parabola's. Here it is so for a much higher level."""
    space = _newton._space(model, float(model.neg_ll()))
    assert len(space.around(0.5 * 6.63)) == 2 * len(model.params)
    with np.errstate(all="ignore"):
        with pytest.raises(_newton.NotFound, match="far out"):
            _newton.bounds(model, "a", 60.0, (1.0,), space.best)


def test_what_is_not_found_is_the_search_s(model, monkeypatch):
    """The search is run as if Newton had not been, with the same answer."""

    def none(*args):
        raise _newton.NotFound("asked not to")

    # (both keep the likelihoods' models by edge)
    model._model_at(np.asarray(model.params, dtype=float))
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


class _Made:
    """A region made up in two dimensions, that a wave goes over."""

    around, bend = _newton.Space.around, _newton.Space.bend

    def __init__(self, high, often, turn):
        self.wave, self.w_hat, self.edges = (
            (high, often, turn),
            np.zeros(2),
            {},
        )

    def F(self, z):
        high, often, turn = self.wave
        wave = np.sin(often * z[0] + turn) * np.sin(often * z[1])
        return float(0.5 * (z @ z) * (1 + high * wave))

    def slope(self, z):
        h = 1e-6 * np.eye(2)
        return np.array([self.F(z + e) - self.F(z - e) for e in h]) / 2e-6


class _Along:
    def __init__(self, angle):
        self.d = np.array([np.cos(angle), np.sin(angle)])

    def __call__(self, z):
        return float(self.d @ z)

    def slope(self, z):
        return self.d

    def bend(self, z, h):
        return np.zeros((2, 2))


@pytest.mark.parametrize("k, first", [(286, 2.586), (463, 2.359)])
def test_another_branch_beyond_the_end_is_met(k, first, monkeypatch):
    """The steps come to an end at 1.95 and 1.97, but the profile is in the
    region on another branch there, and leaves it at ``first``."""
    rng = np.random.default_rng([777, k])
    made = _Made(
        rng.uniform(0, 0.5), rng.uniform(0.5, 2), rng.uniform(0, 6.28)
    )
    along = _Along(rng.uniform(0, 6.28))
    with pytest.raises(_newton.NotFound, match="another branch"):
        _newton.end(made, along, 3.84)
    monkeypatch.setattr(_newton, "_no_other_branch", lambda *args: None)
    assert _newton.end(made, along, 3.84)[0] < first - 0.3


def test_an_item_away_from_its_mode_is_left_to_the_search(model, monkeypatch):
    best = model.neg_ll()
    space = _newton.Space(model, best)
    count = iter([3, 4])
    monkeypatch.setattr(_newton, "unsettled_searches", lambda: next(count))
    with pytest.raises(_newton.NotFound, match="mode was not found"):
        space.F(np.zeros(space.w_hat.size))
