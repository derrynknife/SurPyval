"""A joint model at an infinite age: the chance that an item never fails.

``JointModel.sf(inf)`` was 1 and the prediction's 0, whatever the model. An
item whose marker carries it away from failure for good may never fail, and
one whose marker levels off fails in the end. The references are closed
forms of an item's cumulative hazard for ever, averaged over the paths by a
fine rule of their own, and one-dimensional integrals."""

from __future__ import annotations

import functools

import numpy as np
import pytest
from scipy import integrate, special

from surpyval import ItemLifetime, JointPH, SurpyvalData, Weibull
from surpyval.tests._helpers import fresh_conformance_fit, no_warnings, quietly
from surpyval.univariate.joint import _likelihood, _never, _predict_nodes

Z = [0.0]
LINE = dict(sd_a=0.5, b=0.0025, sd_b=0.0012, alpha=1300.0, beta=1.5)


@functools.cache
def _fit(name):
    return quietly(fresh_conformance_fit, name)


def _model(name, **values):
    """The model ``name`` at the parameters ``values``, the others 0, and
    its marker centred at its reference."""
    fit = _fit(name)
    at = dict(zip(fit.parameter_names, np.zeros(len(fit.params))))
    centre = fit.marker_reference
    at.update(a=3.0 if centre is None else centre, sd_noise=0.3)
    at.update(values)
    assert set(at) == set(fit.parameter_names)
    return fit.with_params([at[n] for n in fit.parameter_names])


def _never_fails(cumhaz, b, sd_b, sd_a):
    """``E[exp(-H)]`` over a level's deviation ``a`` and a slope ``s`` below
    0, ``H = cumhaz(a, s)`` (a slope of 0 or more fails in the end)."""
    x, w = np.polynomial.legendre.leggauss(60)
    # in pieces that halve towards a level path
    edge = -b / sd_b
    ends = edge - np.concatenate([[0.0], 2.0 ** np.arange(-14, 4)])
    y, step = np.linspace(-9.0, 9.0, 1801, retstep=True)
    level = np.exp(-(y**2) / 2) * step
    total = 0.0
    for hi, lo in zip(ends[:-1], ends[1:]):
        z = (hi + lo) / 2 + (hi - lo) / 2 * x
        weight = w * (hi - lo) / 2 * np.exp(-(z**2) / 2)
        H = cumhaz(sd_a * y, (b + sd_b * z)[:, None])
        total += weight @ (np.exp(-H) @ level)
    return total / (2 * np.pi)


@pytest.mark.parametrize(
    "effect, change",
    [
        (1.1, {}),
        (3.0, {}),
        (1.1, dict(b=0.0)),
        (1.1, dict(beta=0.7, sd_a=2.5)),
        (1.1, dict(sd_b=0.0004)),
    ],
)
def test_the_chance_of_never_failing(effect, change):
    v = {**LINE, **change}
    model = _model("WeibullJointPH", marker_effect=effect, **v)

    def cumhaz(a, slope):
        fall = -slope * effect * v["alpha"]
        gone = special.gamma(v["beta"] + 1.0) * fall ** -v["beta"]
        return gone * np.exp(effect * a)

    never = _never_fails(cumhaz, v["b"], v["sd_b"], v["sd_a"])
    prediction = model.predict(Z)
    for value in (
        no_warnings(model.sf, np.inf, Z),
        no_warnings(prediction.sf, np.inf),
        np.exp(-prediction.Hf(np.inf)),
    ):
        np.testing.assert_allclose(value, never, rtol=1e-4)
    for value in (model.ff(np.inf, Z), prediction.ff(np.inf)):
        np.testing.assert_allclose(value, 1.0 - never, rtol=1e-6)
    # running at 300, and the ages with it as they are without it
    given = model.sf([500.0, np.inf], Z, given=300.0)
    assert given[0] == model.sf([500.0], Z, given=300.0)[0]
    np.testing.assert_allclose(given[1] * model.sf(300.0, Z), never, rtol=1e-4)


def test_a_chance_of_never_failing_that_is_not_told_well_says_so():
    # items whose lives differ by e^3.5 a standard deviation, on slopes that
    # matter from 1e4 times alpha on: many running at 1e5 times fail later
    v = dict(sd_a=7.0, b=4e-7, sd_b=1e-7, alpha=1000.0, beta=2.0)
    model = _model("WeibullJointPH", marker_effect=1.0, **v)
    with pytest.warns(UserWarning, match="more than 0.1% out"):
        rough = float(model.sf(np.inf, Z))

    def cumhaz(a, slope):
        gone = special.gamma(3.0) * (-slope * v["alpha"]) ** -2.0
        return gone * np.exp(a)

    never = _never_fails(cumhaz, v["b"], v["sd_b"], v["sd_a"])
    np.testing.assert_allclose(rough, never, rtol=1e-2)


def test_an_integral_that_does_not_settle_is_told_of_once(monkeypatch):
    # not once for each of the late ages tried on the way
    # (as if no steep integral had settled)
    for name, value in dict(SETTLED=-1.0, ROUGH=-1.0, HALVINGS=1).items():
        monkeypatch.setattr(_predict_nodes, name, value)
    model = _model("WeibullJointPH", marker_effect=1.1, **LINE)
    tried = []
    placed = _never.placed
    monkeypatch.setattr(
        _never, "placed", lambda *a, **k: tried.append(1) or placed(*a, **k)
    )
    for ask in (
        lambda: model.sf(np.inf, Z),
        lambda: model.predict(Z).sf(np.inf),
    ):
        tried.clear()
        with pytest.warns(UserWarning, match="did not settle") as caught:
            ask()
        assert len(caught) == 1 < len(tried)


def test_the_chance_of_never_failing_of_an_accelerated_model():
    model = _model("WeibullJointAFT", marker_effect=0.8, **LINE)

    def cumhaz(a, slope):
        used = np.exp(0.8 * a) / (-slope * 0.8)
        return (used / LINE["alpha"]) ** LINE["beta"]

    never = _never_fails(cumhaz, LINE["b"], LINE["sd_b"], LINE["sd_a"])
    np.testing.assert_allclose(model.sf(np.inf, Z), never, rtol=1e-4)
    np.testing.assert_allclose(model.predict(Z).sf(np.inf), never, rtol=1e-4)


def _slope_only(spread):
    """A hazard that follows the marker's slope: a constant multiple of the
    baseline's for each item, whose log has the sd ``spread``."""
    values = dict(sd_a=0.3, b=0.0, sd_b=0.001, alpha=1000.0, beta=1.0)
    return _model(
        "WeibullJointPH[slope]", slope_effect=spread / 0.001, **values
    )


@pytest.mark.parametrize("spread", [0.5, 1.0, 3.0])
def test_items_that_differ_much_all_fail_in_the_end(spread):
    # Their survival falls so slowly that it looks as if it had levelled off.
    prediction = _slope_only(spread).predict(Z)
    ends = prediction.sf([1e6, np.inf])
    assert ends[0] > 0.0 == ends[1]
    assert prediction.ff(np.inf) == 1.0 and prediction.Hf(np.inf) == np.inf


def _two_modes(scales=(900.0, 1200.0), shapes=(0.8, 2.5)):
    """Two failure modes that the marker has no part in."""
    fit = _fit("WeibullJointPH[causes]")
    at = dict(zip(fit.parameter_names, np.zeros(len(fit.params))))
    at.update(sd_a=0.3, sd_b=0.3, sd_noise=0.3)
    for mode, scale, shape in zip(fit.causes, scales, shapes):
        at.update({f"{mode}: alpha": scale, f"{mode}: beta": shape})
    assert set(at) == set(fit.parameter_names)
    return fit.with_params([at[n] for n in fit.parameter_names])


def test_the_modes_split_at_late_ages_and_for_ever():
    # The failures come early in a long interval, and the rule over age saw
    # few of them: 0.4% out at ten scales, 8% at a thousand.
    (a0, a1), (b0, b1) = (900.0, 1200.0), (0.8, 2.5)
    prediction = _two_modes((a0, a1), (b0, b1)).predict(Z)

    def density(t):
        H = (t / a0) ** b0 + (t / a1) ** b1
        return b0 / a0 * (t / a0) ** (b0 - 1.0) * np.exp(-H)

    def exact(t):
        return integrate.quad(
            density, 0.0, min(t, 9e3), points=[1.0, 50.0, 900.0], epsabs=1e-12
        )[0]

    ages = np.array([300.0, 3e3, 1e4, 1e5, 1e6, np.inf])
    first, second = prediction.modes
    by_first = prediction.cif(ages, first)
    np.testing.assert_allclose(by_first, [exact(t) for t in ages], rtol=1e-5)
    by_second = prediction.cif(ages, second)
    np.testing.assert_allclose(
        by_first + by_second, prediction.ff(ages), rtol=1e-12
    )
    # an age on its own as with the others
    for k, t in enumerate(ages):
        np.testing.assert_allclose(
            prediction.cif(t, first), by_first[k], rtol=1e-6
        )


def test_the_modes_add_to_the_chance_of_ever_failing():
    prediction = _fit("WeibullJointPH[causes]").predict([1.0], given=200.0)
    ever = [float(prediction.cif(np.inf, q)) for q in prediction.modes]
    late = [float(prediction.cif(1e4, q)) for q in prediction.modes]
    np.testing.assert_allclose(sum(ever), prediction.ff(np.inf), rtol=1e-12)
    np.testing.assert_allclose(ever, late, rtol=1e-6)


def test_a_chance_of_nothing_leaves_the_other_items_alone():
    # (the rows were put back in place by a product with 0s and 1s)
    model = _two_modes()
    kernel, theta = model._likelihood_model(), model._theta()
    zc = np.zeros((1, 1))
    items = model._item_arrays(np.zeros(2), zc, np.zeros(0), np.zeros(0))
    items.e = np.zeros(2, dtype=int)
    params = np.asarray(
        _likelihood._path_params(
            theta, kernel.layout, items.Z, np.zeros((2, 1, kernel.layout.q))
        )
    )
    with np.errstate(all="ignore"):
        chance = _likelihood.log_cause_fails_between(
            _likelihood.cause_thetas(theta, kernel.layout),
            kernel.path,
            params,
            items,
            np.array([10.0, 10.0]),
            np.array([1e200, 20.0]),
            kernel.centre,
        )
    assert chance[0, 0] == -np.inf
    assert np.isfinite(chance[1, 0])


@pytest.mark.parametrize("bound", ["two-sided", "lower", "upper"])
@pytest.mark.parametrize("on", ["sf", "ff", "Hf"])
def test_bounds_on_the_chance_of_never_failing(on, bound):
    prediction = _fit("WeibullJointPH").predict([1.0], given=200.0)
    ask = functools.partial(prediction.cb, on=on, bound=bound)
    x = np.array([400.0, np.inf, np.nan])
    out = no_warnings(ask, x)
    np.testing.assert_array_equal(out[:1], ask([400.0]))
    assert np.isnan(out[2]).all()
    # as at a late age
    np.testing.assert_allclose(out[1], ask(3e6), rtol=2e-3)
    value = float(getattr(prediction, on)(np.inf))
    if bound == "two-sided":
        assert out[1, 0] < value < out[1, 1]
    else:
        assert (out[1] < value) == (bound == "lower")


@pytest.mark.parametrize("name", ["slope", "markers"])
def test_bounds_where_everyone_fails_in_the_end(name):
    prediction = _fit(f"WeibullJointPH[{name}]").predict([1.0], given=200.0)
    assert prediction.cb(np.inf).tolist() == [0.0, 0.0]
    assert prediction.cb(np.inf, on="ff").tolist() == [1.0, 1.0]
    assert prediction.cb(np.inf, on="ff", bound="upper") == 1.0
    assert prediction.cb(np.inf, bound="lower") == 0.0


def test_bounds_where_the_data_leave_open_that_some_never_fail():
    # One slope for all, which the readings do not tell from a falling one:
    # everyone fails at the estimate, and no one need at the bound. (The
    # bound falls to 5e-40 at 1e4 days first.)
    rng = np.random.default_rng(5)
    items = []
    for k in range(40):
        level = rng.normal(2.0, 0.5)
        life = 60 * rng.weibull(1.5) * np.exp(-0.6 * (level - 2.0))
        end = min(life, 80.0)
        ages = np.arange(0.0, end, 20.0)
        y = level - 0.002 * ages + rng.normal(0.0, 0.6, ages.size)
        outcome = "observed" if life < 80 else "right_censored"
        items.append(
            ItemLifetime(k, **{outcome: end}, markers=dict(zip(ages, y)))
        )
    fitter = JointPH(Weibull, varying=("a",))
    model = quietly(fitter.fit, SurpyvalData.from_items(items))
    assert model.sf(np.inf) == 0.0
    np.testing.assert_allclose(model.cb(np.inf), [0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(
        model.cb(np.inf, on="ff"), [0.0, 1.0], atol=1e-12
    )


def test_bounds_on_the_chance_of_ever_failing_by_a_mode():
    prediction = _fit("WeibullJointPH[causes]").predict([1.0], given=200.0)
    mode = prediction.modes[0]
    low, high = prediction.cb(np.inf, on="cif", mode=mode)
    value = float(prediction.cif(np.inf, mode))
    assert 0.0 < low < value < high < 1.0
    near = prediction.cb(1e4, on="cif", mode=mode)
    np.testing.assert_allclose([low, high], near, rtol=1e-4)


def test_a_missing_covariate_is_nan_for_ever():
    model = _fit("WeibullJointPH")
    assert np.isnan(quietly(model.sf, np.inf, [np.nan]))
    assert np.isnan(quietly(model.cb, [np.inf], [np.nan])).all()
    assert np.isnan(quietly(model.predict, [np.nan]).sf(np.inf))


@pytest.mark.parametrize("power, limited", [(-0.4, True), (0.3, False)])
def test_a_hazard_that_is_a_power_of_age(monkeypatch, power, limited):
    # As a marker that follows the log of age gives: the hazard left after t
    # is t h(t) / -power, or has no limit.
    model = _model("WeibullJointPH", marker_effect=1.0, **LINE)

    def hazard(theta, path, params, arrays, s, centre):
        return ((power - 1.0) * np.log(s) - 1.0)[:, None, :]

    monkeypatch.setattr(_never, "log_hazard", hazard)
    t = np.array([2e3])
    items = model._item_arrays(t, np.zeros((1, 1)), np.zeros(0), np.zeros(0))
    ever = _never.log_outlives(
        model._theta(),
        model._likelihood_model(),
        items,
        np.zeros((1, 1, 2)),
        t,
    )
    left = t**power * np.exp(-1.0) / -power if limited else np.inf
    np.testing.assert_allclose(ever[0], -left, rtol=1e-10)
