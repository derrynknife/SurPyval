"""``mrl``, ``rmst`` and their bounds, and a mixture's moments, for the two
models of a life that are no single distribution: a mixture and a
Royston-Parmar spline (principle 1: the same names as every other model)."""

import numpy as np
import pytest
from scipy.integrate import quad

import surpyval as sp

RNG = np.random.default_rng(1)
X = np.r_[5 * RNG.weibull(1.5, 40), 20 + 3 * RNG.weibull(3, 40)]
C = (RNG.random(80) < 0.2).astype(int)
AGES = [0.0, 5.0, 15.0]
KEYS = ("rmst", "se", "lower", "upper", "tau")


def _mixture(dist=sp.Weibull):
    return sp.MixtureModel.fit(X, c=C, dist=dist, m=2)


def _spline(**given):
    return sp.RoystonParmar.fit(X, c=C, **given)


FITS = {
    "mixture": _mixture,
    "mixture of Normals": lambda: _mixture(sp.Normal),
    "spline": lambda: _spline(df=3),
}


def _area(model, a, b):
    marks = [v for v in (1.0, 5.0, 10.0, 20.0, 25.0) if a < v < b]
    found = quad(lambda t: float(model.sf(t)), a, b, points=marks, limit=400)
    return found[0]


@pytest.mark.parametrize("fit", FITS.values(), ids=FITS)
def test_the_values_are_the_areas_under_sf(fit):
    model = fit()
    far = 120.0
    want = [_area(model, a, far) / float(model.sf(a)) for a in AGES]
    assert np.allclose(model.mrl(AGES), want, rtol=1e-6)
    assert np.isnan(model.mrl(np.nan))
    for tau in (0.0, 4.0, 22.0):
        want = _area(model, 0.0, tau) if tau else 0.0
        found = model.rmst(tau)
        assert tuple(found) == KEYS
        assert found["rmst"] == pytest.approx(want, rel=1e-8)
        assert model.mean(tau=tau) == found["rmst"]
        assert found["lower"] <= found["rmst"] <= found["upper"] <= tau


@pytest.mark.parametrize("name", ["mixture", "spline"])
def test_before_time_0_nothing_has_been_used_up(name):
    model = FITS[name]()
    assert model.mrl([0.0, -3.0]) == pytest.approx(
        [model.mean(), model.mean() + 3.0]
    )
    assert np.allclose(model.mrl_cb(0.0), model.mean_cb(), rtol=1e-5)


def test_a_mixtures_moments_are_its_densitys():
    for dist, low in ((sp.Weibull, 0.0), (sp.Normal, -60.0)):
        model = _mixture(dist)
        raw = [
            quad(
                lambda t: t**k * float(model.df(t)),
                low,
                120,
                points=[0.0 if low else 0.5, 5.0, 20.0, 25.0],
                limit=500,
            )[0]
            for k in (1, 2, 3)
        ]
        assert model.mean() == pytest.approx(raw[0], rel=1e-6)
        assert [model.moment(k) for k in (1, 2, 3)] == pytest.approx(
            raw, rel=1e-6
        )
        assert model.var() == pytest.approx(raw[1] - raw[0] ** 2, rel=1e-6)


def test_an_infinite_mean_is_infinite_at_every_age():
    # The LogLogistic of shape 0.9 has no mean, however few units it takes
    model = sp.MixtureModel.from_params(
        sp.LogLogistic, [[10, 3], [10, 0.9]], [0.999, 0.001]
    )
    assert np.all(np.isposinf(model.mrl([0.0, 5.0, 100.0])))
    assert np.isposinf(model.var())
    assert 0 < model.mean(tau=50) < 50


def test_far_in_the_tail_the_longest_lived_component_is_left():
    model = sp.MixtureModel.from_params(
        sp.Weibull, [[1.0, 2.0], [50.0, 2.0]], [0.9, 0.1]
    )
    assert model.sf(3000.0) == 0
    want = sp.Weibull.mrl(3000.0, 50.0, 2.0)
    assert model.mrl(3000.0) == pytest.approx(float(want), rel=1e-10)


def test_a_mixture_of_counts():
    model = sp.MixtureModel.from_params(
        sp.Geometric, [[0.5], [0.1]], [0.4, 0.6]
    )
    counts = np.arange(1, 2000)
    chance = model.df(counts)
    for age in (0, 3):
        left = counts > age
        want = np.sum((counts - age)[left] * chance[left]) / model.sf(age)
        assert model.mrl(age) == pytest.approx(float(want), rel=1e-8)
    with pytest.raises(ValueError, match="rmst is not available for a disc"):
        model.rmst(5)


@pytest.mark.parametrize("method", ["wald", "lr"])
def test_a_spline_with_no_inner_knot_is_a_weibull(method):
    spline, weibull = _spline(df=1), sp.Weibull.fit(X, c=C)
    rtol = 1e-4 if method == "wald" else 1e-3
    for tau in (5.0, 20.0):
        a, b = spline.rmst(tau), weibull.rmst(tau)
        assert [a[k] for k in KEYS] == pytest.approx(
            [b[k] for k in KEYS], rel=1e-4
        )
        for bound in ("two-sided", "lower", "upper"):
            assert np.allclose(
                spline.rmst_cb(tau, bound=bound, method=method),
                weibull.rmst_cb(tau, bound=bound, method=method),
                rtol=rtol,
            )
    for bound in ("two-sided", "lower"):
        assert np.allclose(
            spline.mrl_cb([0.0, 10.0], bound=bound, method=method),
            weibull.mrl_cb([0.0, 10.0], bound=bound, method=method),
            rtol=rtol,
        )
    assert np.allclose(spline.mrl(AGES), weibull.mrl(AGES), rtol=1e-4)


@pytest.mark.parametrize("fit", FITS.values(), ids=FITS)
def test_several_horizons_and_none(fit):
    model = fit()
    found = model.rmst_cb([0.0, 5.0, np.nan, 20.0])
    assert found.shape == (4, 2)
    assert np.all(found[0] == 0) and np.all(np.isnan(found[2]))
    whole = model.rmst()
    assert whole["tau"] == X.max()
    assert np.allclose(model.rmst_cb(), [whole["lower"], whole["upper"]])


@pytest.mark.parametrize("name", ["mixture", "spline"])
def test_the_bootstrap_bounds(name):
    model = FITS[name]()
    for method in ("rmst_cb", "mrl_cb"):
        with pytest.warns(UserWarning, match="bootstrap refits are few"):
            low, high = getattr(model, method)(
                10.0, method="bootstrap", n_boot=20, random_state=1
            )
        assert 0 < low < high


@pytest.mark.parametrize("name", ["mixture", "spline"])
def test_what_is_refused(name):
    model = FITS[name]()
    for tau in (-1.0, np.inf):
        with pytest.raises(ValueError, match="not a finite time at or above"):
            model.rmst(tau)
    with pytest.raises(ValueError, match="rmst takes one tau; rmst_cb"):
        model.rmst([1.0, 2.0])
    with pytest.raises(ValueError, match="has no exact bound"):
        model.rmst_cb(5.0, method="exact")
    # A restored model keeps its covariance and not its times
    kept = type(model).from_dict(model.to_dict())
    with pytest.raises(ValueError, match="Give tau"):
        kept.rmst()
    assert kept.rmst(10.0) == pytest.approx(model.rmst(10.0))
    # One with no covariance has the estimate alone
    bare = (
        sp.MixtureModel.from_params(sp.Weibull, model.params, model.w)
        if name == "mixture"
        else model.with_params(model.params)
    )
    with pytest.raises(ValueError, match=r"is model.mean\(tau=10\)"):
        bare.rmst(10.0)
    assert bare.mean(tau=10) == pytest.approx(model.mean(tau=10))


@pytest.mark.parametrize(
    "name, args",
    [
        *((name, (5.0,)) for name in ("sf", "ff", "df", "hf", "Hf")),
        ("qf", (0.5,)),
        ("cs", (5.0, 8.0)),
        ("mean", ()),
        ("random", (3,)),
    ],
)
def test_a_mixture_does_not_ignore_what_it_does_not_take(name, args):
    # random(3, seed=1) was a draw without a seed, and sf(5, 8) was sf(5)
    call = getattr(_mixture(), name)
    call(*args)
    with pytest.raises(TypeError, match="unexpected keyword argument 'seed'"):
        call(*args, seed=1)
    with pytest.raises(TypeError, match="positional argument"):
        call(*args, 8.0, 9.0)


@pytest.mark.parametrize("name", ["mixture", "spline"])
def test_a_likelihood_ratio_bound_past_the_level_tested_says_so(name):
    model = FITS[name]()
    for call in (model.mrl_cb, model.rmst_cb):
        with pytest.warns(UserWarning, match="are tested up to 99%") as said:
            call(5.0, alpha_ci=0.005, bound="lower", method="lr")
        assert len(said) == 1 and said[0].filename == __file__
