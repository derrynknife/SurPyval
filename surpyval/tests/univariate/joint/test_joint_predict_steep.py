"""A joint model's predictions where the marker acts strongly (#2234).

The survival then cuts the normal of an item's path parameters off, which
the adaptive Gauss-Hermite grid follows slowly: a small chance of failure
was up to 7% out, in silence. The first references are one-dimensional
integrals, by the trapezoid on 80,001 points: the fleets' markers are level
but for spreads of 1e-9. Where the slopes are spread too, and the edge at
which the survival falls is curved, they are the trapezoid's in every
varying parameter."""

from __future__ import annotations

import functools
import tracemalloc

import numpy as np
import pytest
from scipy import special

from surpyval import JointPH, Weibull
from surpyval.degradation import LinearPath
from surpyval.tests._helpers import fresh_conformance_fit, no_warnings, quietly
from surpyval.tests.univariate.joint import _multi_fleet
from surpyval.tests.univariate.joint.test_joint_laplace import knots_at
from surpyval.tests.univariate.joint.test_joint_random_effects import (
    _model_at,
)
from surpyval.univariate.joint import (
    _laplace,
    _likelihood,
    _predict_nodes,
)

T = np.array([50.0, 200.0, 500.0, 1000.0])
Z, STEP = np.linspace(-12.0, 12.0, 80001, retstep=True)
NORMAL = np.exp(-(Z**2) / 2) / np.sqrt(2 * np.pi) * STEP
TINY = 1e-9


@functools.cache
def _fit(name):
    return fresh_conformance_fit(name)


def _level(name, slope, beta=3.0):
    """The model ``name`` with a level marker (sd 0.5) whose log
    cumulative hazard has the slope ``slope`` per standard deviation."""
    fit = _fit(name)
    effect = slope / 0.5
    if name == "WeibullJointAFT":
        effect /= beta
    values = dict(zip(fit.parameter_names, np.zeros(len(fit.params))))
    values.update(
        a=fit.marker_reference,
        sd_a=0.5,
        sd_b=TINY,
        sd_noise=0.1,
        alpha=1000.0,
        beta=beta,
        marker_effect=effect,
    )
    return fit.with_params([values[n] for n in fit.parameter_names])


def _cumhaz(t, slope, beta=3.0):
    return (t[:, None] / 1000.0) ** beta * np.exp(np.minimum(slope * Z, 700))


@pytest.mark.parametrize("name", ["WeibullJointAFT", "WeibullJointPH"])
@pytest.mark.parametrize("slope", [1.0, 1.5, 3.0, 4.5, 15.0, 300.0])
def test_a_strong_effect_is_integrated_closely(name, slope):
    prediction = _level(name, slope).predict(Z=[0.0])
    H = _cumhaz(T, slope)
    chance = -np.expm1(-H) @ NORMAL
    density = (H * np.exp(-H)) @ NORMAL * 3.0 / T
    np.testing.assert_allclose(
        no_warnings(prediction.ff, T), chance, rtol=2e-5
    )
    np.testing.assert_allclose(
        no_warnings(prediction.df, T), density, rtol=2e-5
    )


def test_a_strong_effect_given_readings():
    # The readings of a level marker tell its value to a normal's: the
    # integral is over that, times the survival to the last of them
    slope, noise, given = 6.0, 0.1, 300.0
    model = _level("WeibullJointPH", slope)
    readings = {0.0: 0.45, 150.0: 0.2, 300.0: 0.3}
    log_w = -(Z**2) / 2 - _cumhaz(np.array([given]), slope)[0]
    for y in readings.values():
        log_w = log_w - ((y - 0.5 * Z) / noise) ** 2 / 2
    w = np.exp(log_w - log_w.max())
    late = T[T > given]
    more = _cumhaz(late, slope) - _cumhaz(np.array([given]), slope)
    prediction = model.predict(
        Z=[0.0],
        markers={
            age: model.marker_reference + y for age, y in readings.items()
        },
        given=given,
    )
    np.testing.assert_allclose(
        no_warnings(prediction.ff, late),
        -np.expm1(-more) @ w / w.sum(),
        rtol=2e-5,
    )
    # and the marker's mean, over the same nodes
    np.testing.assert_allclose(
        prediction.marker([given]) - model.marker_reference,
        0.5 * Z @ w / w.sum(),
        rtol=1e-5,
    )


@pytest.mark.parametrize("slope", [1.25, 3.0])
def test_a_strong_effect_with_three_varying_parameters(slope):
    model = _model_at("diagonal", {})
    values = dict(zip(model.parameter_names, model.params))
    values.update(b=0.0, c=0.0, sd_a=0.5, sd_b=TINY, sd_c=TINY)
    values.update(a=model.marker_reference, marker_effect=2.0 * slope)
    values.update(alpha=1000.0, beta=3.0)
    model.params = np.array([values[n] for n in model.parameter_names])
    np.testing.assert_allclose(
        no_warnings(model.ff, T),
        -np.expm1(-_cumhaz(T, slope)) @ NORMAL,
        rtol=2e-5,
    )


@functools.cache
def _two_markers():
    x, c, markers, _ = _multi_fleet.simulate(n=15, seed=0)
    fitter = JointPH(
        Weibull,
        {"vibration": LinearPath, "temperature": LinearPath},
        random_effects="diagonal",
    )
    return quietly(fitter.fit, x, c=c, markers=markers)


@pytest.mark.parametrize("slope", [1.05, 3.0])
def test_a_strong_effect_with_four_varying_parameters(slope):
    # Both markers' levels act, so the slope is across two parameters
    fit = _two_markers()
    values = dict(zip(fit.parameter_names, fit.params))
    for marker in ("vibration", "temperature"):
        values[f"{marker}.a"] = fit.marker_reference[marker]
        values[f"{marker}.b"] = 0.0
        values[f"sd_{marker}.a"] = 0.5
        values[f"sd_{marker}.b"] = TINY
        values[f"{marker}.marker_effect"] = np.sqrt(2.0) * slope
    values.update(alpha=1000.0, beta=3.0)
    model = fit.with_params([values[n] for n in fit.parameter_names])
    assert model._layout.q == 4
    np.testing.assert_allclose(
        no_warnings(model.ff, T),
        -np.expm1(-_cumhaz(T, slope)) @ NORMAL,
        rtol=2e-5,
    )


def _survival(ages, effect, beta, level, rise, dims, points):
    """The survival to ``ages`` where the marker is ``level[0] + level[1]
    z_1 + rise(z, s)`` at age ``s`` above its reference, and the hazard's
    scale is 1,000: the trapezoid's in ``z_1`` and the ``dims`` other
    normals ``z``. ``rise`` takes ``z_1`` too, as ``z[0]``."""
    grid, step = np.linspace(-8.5, 8.5, points, retstep=True)
    weight = np.exp(-(grid**2) / 2) * step / np.sqrt(2 * np.pi)
    z = np.meshgrid(*([grid] * (dims + 1)), indexing="ij", sparse=True)
    w = functools.reduce(np.multiply.outer, [weight] * (dims + 1))
    x, gauss = np.polynomial.legendre.leggauss(12)
    out = []
    for age in ages:
        # (closer at the first ages: a hazard that falls is all there)
        ends = age * np.concatenate([[0.0], 0.5 ** np.arange(9.0)[::-1]])
        ends = np.union1d(ends, age * np.linspace(0.5, 1.0, 5))
        half = np.diff(ends)[:, None] / 2
        s = (ends[:-1, None] + half * (x + 1)).ravel()
        H = 0.0
        for at, share in zip(s, (half * gauss).ravel()):
            log_h = effect * (level[0] + level[1] * z[0] + rise(z, at))
            H = H + share * beta / 1000.0 * (at / 1000.0) ** (
                beta - 1
            ) * np.exp(np.minimum(log_h, 600.0))
        out.append(np.sum(w * np.exp(-H)))
    return np.array(out)


@pytest.mark.parametrize(
    "effect, corr, slope, beta",
    [
        # high items fail and so do those that climb: the edge is bent, and
        # with one slope for all of it 0.3157 was given for 0.3094 at 700
        (-6.8, -0.7, 0.0027, 1.1),
        (6.8, -0.7, 0.0027, 1.1),
        (-15.0, 0.9, 0.001, 1.5),
        (4.0, -0.95, -0.001, 2.0),
    ],
)
def test_a_curved_edge_is_followed_to_late_ages(effect, corr, slope, beta):
    fit = _fit("WeibullJointPH")
    level, sd, sd_b = (0.2, 0.54), 0.54, 0.0019
    values = dict(zip(fit.parameter_names, np.zeros(len(fit.params))))
    values.update(a=fit.marker_reference + level[0], sd_a=sd)
    values.update(b=slope, sd_b=sd_b, corr_a_b=corr, sd_noise=0.3)
    values.update(alpha=1000.0, beta=beta, marker_effect=effect)
    model = fit.with_params([values[n] for n in fit.parameter_names])
    ages = np.array([100.0, 700.0, 1500.0])
    own = np.sqrt(1 - corr**2)

    def rise(z, s):
        return (slope + sd_b * (corr * z[0] + own * z[1])) * s

    survives = _survival(ages, effect, beta, level, rise, 1, 601)
    np.testing.assert_allclose(
        no_warnings(model.sf, ages, Z=[0.0]), survives, rtol=1e-4
    )
    np.testing.assert_allclose(
        model.ff(ages, Z=[0.0]), 1 - survives, rtol=1e-4
    )


@pytest.mark.parametrize("effect", [-8.0, 6.0])
def test_a_curved_edge_with_three_varying_parameters(effect):
    model = _model_at("diagonal", {})
    sds = 0.4, 5e-4, 3e-7
    values = dict(zip(model.parameter_names, model.params))
    values.update(a=model.marker_reference, b=5e-4, c=-6e-7)
    values.update(zip(("sd_a", "sd_b", "sd_c"), sds))
    values.update(alpha=1000.0, beta=2.0, marker_effect=effect)
    model.params = np.array([values[n] for n in model.parameter_names])

    def rise(z, s):
        return (5e-4 + sds[1] * z[1]) * s + (-6e-7 + sds[2] * z[2]) * s**2

    survives = _survival(T[1:], effect, 2.0, (0.0, sds[0]), rise, 2, 101)
    np.testing.assert_allclose(
        no_warnings(model.sf, T[1:]), survives, rtol=1e-4
    )


def _curving(b, sd_b, c, sd_c, beta=1.5):
    """A model whose items' markers curve: ``b`` and its spread a scale of
    1,000, ``c`` and its a scale squared."""
    model = _model_at("diagonal", {})
    values = dict(zip(model.parameter_names, model.params))
    values.update(a=model.marker_reference, sd_a=0.5, marker_effect=1.0)
    values.update(b=b * 1e-3, sd_b=sd_b * 1e-3, c=c * 1e-6, sd_c=sd_c * 1e-6)
    values.update(alpha=1000.0, beta=beta)
    return model.with_params([values[n] for n in model.parameter_names])


def _curved_survival(until, b, sd_b, c, sd_c, beta=1.5, points=6):
    """The survival of an item of :func:`_curving` to ``until`` scales: by
    Gauss and Legendre's points in ``z_b`` and ``z_c``, closer towards ``b =
    0`` and ``c = 0``, and the trapezoid in the level and the ages' logs."""
    x, w = np.polynomial.legendre.leggauss(points)

    def nodes(centre, least):
        near = 2.0 ** np.arange(least, 4)
        ends = centre + np.concatenate([-near[::-1], [0.0], near])
        half = np.diff(ends)[:, None] / 2
        z = ends[:-1, None] + half * (x + 1)
        weight = half * w * np.exp(-(z**2) / 2) / np.sqrt(2 * np.pi)
        return z.ravel(), weight.ravel()

    z_b, w_b = nodes(-b / sd_b, -12)
    z_c, w_c = nodes(-c / sd_c, -20)
    y, step = np.linspace(-8.0, 8.0, 61, retstep=True)
    level = np.exp(-(y**2) / 2) * step / np.sqrt(2 * np.pi)
    log_t, gap = np.linspace(np.log(1e-5), np.log(until), 500, retstep=True)
    t, gap = np.exp(log_t), np.full(500, gap)
    gap[-1] /= 2
    rise = (b + sd_b * z_b)[None, :, None] * t
    rise = rise + (c + sd_c * z_c)[:, None, None] * t**2
    log_h = np.log(beta * gap) + beta * log_t + rise
    H = np.exp(np.minimum(log_h, 500.0)).sum(axis=2)
    survives = np.exp(-H[..., None] * np.exp(0.5 * y)) @ level
    return w_c @ survives @ w_b


@pytest.mark.parametrize(
    "path", [(0.5, 0.5, 10.0, 10.0), (0.0, 0.5, 3.0, 3.0), (0.5, 0.5, 0.0, 10)]
)
def test_the_cut_is_found_below_any_hazard(path):
    # At a thousand scales the log hazard of a path that curves up is in the
    # millions. It was cut short at 1e6, where Newton's search for the cut
    # found no slope and stepped past it: the survival was 0.2%, 0.1% and
    # 0.03% out, with no warning
    expected = _curved_survival(1e3, *path)
    survives = no_warnings(_curving(*path).sf, 1e6)
    np.testing.assert_allclose(survives, expected, rtol=1e-4)


def test_an_average_that_still_moves_says_so(monkeypatch):
    # With 15 points across the slope each way it is 1.1% out, and with 13
    # it is as far out, which was taken for having settled
    path = (1.0, 2.0, 0.25, 0.5, 1.0)
    model = _curving(*path)
    with pytest.warns(UserWarning, match="more than 0.1% out") as caught:
        survives = float(model.sf(1e6))
    assert len(caught) == 1
    assert 0.005 < abs(survives / _curved_survival(1e3, *path) - 1) < 0.02
    monkeypatch.setattr(_predict_nodes, "STILL_MOVES", {})
    assert no_warnings(model.sf, 1e6) == survives


def test_an_integral_that_does_not_settle_says_so(monkeypatch):
    # (no case is known that does not: so a tolerance none can meet)
    monkeypatch.setattr(_predict_nodes, "SETTLED", 1e-30)
    monkeypatch.setattr(_predict_nodes, "ROUGH", 1e-30)
    monkeypatch.setattr(_predict_nodes, "HALVINGS", 2)
    model = _level("WeibullJointPH", 3.0)
    with pytest.warns(UserWarning, match="did not settle") as caught:
        model.ff([500.0], Z=[0.0])
    assert len(caught) == 1 and caught[0].filename == __file__


def test_ages_far_past_any_life():
    # A search for a life goes out to ages at which only the items whose
    # marker falls still run: the hazard's slope is in the thousands there,
    # and it climbs without end on the others' paths. With a shape of 1 an
    # item's cumulative hazard is in closed form.
    fit = _fit("WeibullJointPH")
    level, rate, alpha = 0.6, 0.0014, 800.0
    values = dict(zip(fit.parameter_names, np.zeros(len(fit.params))))
    values.update(a=fit.marker_reference, sd_a=level, b=0.0025, sd_b=rate)
    values.update(sd_noise=0.5, alpha=alpha, beta=1.0, marker_effect=1.0)
    model = fit.with_params([values[n] for n in fit.parameter_names])
    ages = np.array([700.0, 5e3, 1e5, 2e6])
    x, w = np.polynomial.legendre.leggauss(20)
    # the rate's integral in pieces that halve towards a level path
    ends = 0.05 * 0.5 ** np.arange(30)
    ends = np.concatenate([-ends, [0.0], ends[::-1]])
    half = np.diff(ends)[:, None] / 2
    b = (ends[:-1, None] + half * (x + 1)).ravel()
    log_w = np.log((half * w).ravel()) - ((b - 0.0025) / rate) ** 2 / 2
    weight = np.exp(log_w - np.log(rate * np.sqrt(2 * np.pi)))
    z, step = np.linspace(-9.0, 9.0, 361, retstep=True)
    normal = np.exp(-(z**2) / 2) / np.sqrt(2 * np.pi) * step
    with np.errstate(over="ignore"):
        time_part = np.expm1(np.outer(ages, b)) / b / alpha
        survives = np.exp(-time_part[:, :, None] * np.exp(level * z))
    np.testing.assert_allclose(
        no_warnings(model.ff, ages, Z=[0.0]),
        1.0 - (survives @ normal) @ weight,
        rtol=2e-5,
    )


def test_the_chance_of_never_failing():
    # A marker that falls has a hazard with a finite integral, in closed
    # form: at the last ages a search for a mean goes to, the survival is
    # that. (The mode's search stopped short of the falling paths there,
    # and the mean was finite.)
    fit = _fit("WeibullJointPH")
    values = dict(zip(fit.parameter_names, np.zeros(len(fit.params))))
    values.update(a=fit.marker_reference, sd_a=0.5, b=0.0025, sd_b=0.0012)
    values.update(sd_noise=0.3, alpha=1300.0, beta=1.5, marker_effect=1.1)
    model = fit.with_params([values[n] for n in fit.parameter_names])
    grid, step = np.linspace(-8.0, 8.0, 1601, retstep=True)
    normal = np.exp(-(grid**2) / 2) * step / np.sqrt(2 * np.pi)
    x, w = np.polynomial.legendre.leggauss(200)
    z = -0.0025 / 0.0012 - 3.0 * (x + 1)
    fall = -(0.0025 + 0.0012 * z) * 1.1 * 1300.0
    H = special.gamma(2.5) * fall**-1.5 * np.exp(1.1 * 0.5 * grid)[:, None]
    never = normal @ np.exp(-H) @ (w * 3.0 * np.exp(-(z**2) / 2))
    never /= np.sqrt(2 * np.pi)
    prediction = model.predict(Z=[0.0])
    np.testing.assert_allclose(
        no_warnings(prediction.sf, [1e5, 1.3e6]), never, rtol=1e-4
    )
    with pytest.warns(UserWarning, match="mean failure age is infinite"):
        assert np.isinf(prediction.mean())


def test_a_quantile_does_not_ask_for_ages_far_past_it(monkeypatch):
    # (their integrals take the longest, in time and memory)
    prediction = _fit("WeibullJointPH").predict(Z=[1.0])
    asked = []
    known = type(prediction)._log_sf_hf

    def watched(self, x, *args, **options):
        asked.append(np.array(x))
        return known(self, x, *args, **options)

    monkeypatch.setattr(type(prediction), "_log_sf_hf", watched)
    median = no_warnings(prediction.qf, 0.5)
    np.testing.assert_allclose(prediction.ff(median), 0.5, rtol=1e-9)
    assert np.max(np.concatenate(asked)) < 5.0 * median
    # one that is never reached is told from the last age
    asked.clear()
    assert np.isinf(prediction.qf(1 - 1e-4))
    assert sum(len(x) for x in asked) < 70


@pytest.mark.parametrize("rise", [11.0, 24.0, 45.0])
def test_a_hazard_that_climbs_steeply_with_age(rise):
    # ... along the path: its log rises by ``rise`` to the last age
    fit = _fit("WeibullJointPH")
    last, alpha = 1000.0, 1000.0 * np.exp(rise / 3.0)
    values = dict(zip(fit.parameter_names, np.zeros(len(fit.params))))
    values.update(a=fit.marker_reference, b=rise / last, sd_a=0.5)
    values.update(sd_b=TINY, sd_noise=0.1, alpha=alpha, beta=3.0)
    values.update(marker_effect=1.0)
    model = fit.with_params([values[n] for n in fit.parameter_names])
    ages = np.array([0.8, 0.95, 1.0]) * last
    nodes, weights = np.polynomial.legendre.leggauss(200)
    s = ages[:, None] * (nodes + 1) / 2
    baseline = 3.0 / alpha * (s / alpha) ** 2 * np.exp(rise * s / last)
    H = (baseline @ weights) * ages / 2
    np.testing.assert_allclose(
        no_warnings(model.ff, ages, Z=[0.0]),
        -np.expm1(-H[:, None] * np.exp(0.5 * Z)) @ NORMAL,
        rtol=2e-5,
    )


def test_the_failure_modes_chances_where_the_marker_acts_strongly():
    # The two modes' hazards in a fixed ratio: each has that share of F
    fit, slope = _fit("WeibullJointPH[causes]"), 4.0
    values = dict(zip(fit.parameter_names, np.zeros(len(fit.params))))
    values.update(a=fit.marker_reference, sd_a=0.5, sd_b=TINY, sd_noise=0.1)
    shares = {"a": 0.25, "b": 0.75}
    for mode, share in shares.items():
        values[f"{mode}: alpha"] = 1000.0 * share ** (-1 / 3.0)
        values[f"{mode}: beta"] = 3.0
        values[f"{mode}: marker_effect"] = 2.0 * slope
    model = fit.with_params([values[n] for n in fit.parameter_names])
    chance = -np.expm1(-_cumhaz(T, slope)) @ NORMAL
    for mode, share in shares.items():
        np.testing.assert_allclose(
            no_warnings(model.predict(Z=[0.0]).cif, T, mode=mode),
            share * chance,
            rtol=2e-5,
        )


def test_ages_asked_together_and_apart_agree():
    # An item's early ages are on the grid, its late ones on the steep
    # rule: in one call the rows of the first are filled up
    fit = _fit("WeibullJointPH")
    params = fit.params.copy()
    params[list(fit.parameter_names).index("marker_effect")] *= 2.0
    model = fit.with_params(params)
    ages = np.linspace(50.0, 900.0, 6)
    apart = [model.ff(t, Z=[1.0]) for t in ages]
    np.testing.assert_allclose(model.ff(ages, Z=[1.0]), apart, rtol=1e-5)


@pytest.mark.parametrize(
    "name", ["WeibullJointAFT", "WeibullJointPH", "WeibullJointPH[weight]"]
)
def test_ordinary_predictions_are_on_the_grid_as_they_were(name, monkeypatch):
    def refuse(*args):
        raise AssertionError("an ordinary prediction left the grid")

    # (the fit first: it may copy)
    fit = _fit(name)
    monkeypatch.setattr(_predict_nodes, "_steep", refuse)
    monkeypatch.setattr(_predict_nodes.copy, "copy", refuse)
    chance = no_warnings(fit.ff, [15.0, 365.0, 730.0, 1500.0], Z=[1.0])
    assert np.all(np.diff(chance) > 0)


def _by_part_of(monkeypatch, part):
    """Watch the rows of each part of the predictions' integrals, with as
    many nodes at once as ``part``."""
    from surpyval.univariate.joint import joint_model

    rows = []
    known = _predict_nodes.placed

    def watched(*args, **options):
        model, parts = known(*args, **options)

        def each():
            for some, nodes in parts:
                rows.append(len(some))
                yield some, nodes

        return model, each()

    monkeypatch.setattr(joint_model, "placed", watched)
    monkeypatch.setattr(_predict_nodes, "PART", part)
    monkeypatch.setattr(_likelihood, "_AT_ONCE", 5)
    return rows


def _asked(kind):
    """A prediction of each kind, as a function without arguments."""
    ages = np.linspace(50.0, 1200.0, 12)
    if kind == "two markers":
        prediction = _two_markers().predict(
            markers={"vibration": {0.0: 1.0}}, given=0.0
        )
        life = prediction.qf(0.5)
        return lambda: prediction.df(life * np.linspace(0.1, 2.0, 12))
    if kind.startswith("causes"):
        causes = _fit("WeibullJointPH[causes]").predict(Z=[1.0])
        mode = causes.modes[0]
        if kind == "causes, cif":
            return lambda: causes.cif(ages, mode=mode)
        return lambda: causes.cb(ages[::2], on="cif", mode=mode)
    fit = _fit("WeibullJointPH")
    if kind == "a bend":
        # (steep rows and ordinary ones, some followed across the slope)
        params = fit.params.copy()
        params[list(fit.parameter_names).index("marker_effect")] *= 2.0
        prediction = fit.with_params(params).predict(Z=[1.0])
        return lambda: prediction.hf(ages)
    if kind == "bound":
        return lambda: fit.predict(Z=[1.0]).cb(ages)
    prediction = _level("WeibullJointPH", 3.0).predict(Z=[0.0])
    return lambda: getattr(prediction, kind)(ages)


@pytest.mark.parametrize(
    "kind",
    [
        "sf",
        "hf",
        "a bend",
        "bound",
        "causes, cif",
        "causes, bound",
        "two markers",
    ],
)
def test_the_ages_are_worked_through_in_parts(kind, monkeypatch):
    # (so that the memory they take is bounded, #2266) ... to the same
    # numbers
    asked = _asked(kind)
    at_once = quietly(asked)
    rows = _by_part_of(monkeypatch, 500)
    np.testing.assert_allclose(quietly(asked), at_once, rtol=1e-12)
    assert len(rows) > 2 and max(rows) < 12


def _six_varying():
    return knots_at().predict(
        markers={0.0: 3.6, 0.5: 4.2, 1.0: 4.6}, given=1.0
    )


@pytest.mark.parametrize("asked", ["sf", "hf"])
def test_2266_laplaces_integrand_is_evaluated_in_parts(asked, monkeypatch):
    # ... and only that. Its curvature is taken from differences that make
    # rounding ten thousand times larger, so the products of the ages asked
    # for together stay together: apart, the hazard moved by 2e-11.
    asked = getattr(_six_varying(), asked)
    ages = np.linspace(1.1, 2.0, 12)
    at_once = quietly(asked, ages)
    rows = []
    known = _likelihood.log_integrand

    def watched(theta, model, arrays, nodes, *args):
        rows.append(len(nodes[0]))
        return known(theta, model, arrays, nodes, *args)

    monkeypatch.setattr(_likelihood, "log_integrand", watched)
    monkeypatch.setattr(_laplace, "AT_ONCE", 500, raising=False)
    monkeypatch.setattr(_likelihood, "_AT_ONCE", 5, raising=False)
    np.testing.assert_allclose(quietly(asked, ages), at_once, rtol=1e-12)
    assert len(rows) > 2 and max(rows) < 12


@pytest.mark.parametrize("kind", ["ordinary", "steep", "hazard", "laplace"])
def test_2266_memory_does_not_grow_with_the_ages(kind, monkeypatch):
    # 6 to 50 KB an age before: 1.1 GB for 47,000 ordinary ones
    last, most = 1000.0, 2000
    if kind == "steep":
        prediction = _level("WeibullJointPH", 3.0).predict(Z=[0.0])
    elif kind == "laplace":
        # (184 KB an age before. The values at its stencil's 146 points at a
        # time, 1.2 KB, are kept for every age.)
        prediction, last, most = _six_varying(), 2.0, 6000
    else:
        prediction = _fit("WeibullJointPH[diagonal]").predict(Z=[1.0])
    asked = prediction.hf if kind == "hazard" else prediction.sf
    monkeypatch.setattr(_predict_nodes, "PART", 5000)
    monkeypatch.setattr(_likelihood, "_AT_ONCE", 100, raising=False)
    monkeypatch.setattr(_laplace, "AT_ONCE", 5000, raising=False)
    few, many = 150, 900
    asked(np.linspace(last / 100, last, 5))
    peaks = []
    for n in (few, many):
        ages = np.linspace(last / 100, last, n)
        tracemalloc.start()
        asked(ages)
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
    assert (peaks[1] - peaks[0]) / (many - few) < most, peaks


@pytest.mark.parametrize("asked", ["sf", "ff", "Hf", "mean", "hf"])
def test_2266_the_survival_alone_does_not_work_out_the_hazard(
    asked, monkeypatch
):
    # (it takes about as long again)
    from surpyval.univariate.joint import joint_model

    prediction = _fit("WeibullJointPH").predict(Z=[1.0])
    powers = set()
    known = _predict_nodes.log_integrals

    def watched(theta, model, arrays, nodes, t, d, *args):
        powers.update(np.unique(d))
        return known(theta, model, arrays, nodes, t, d, *args)

    monkeypatch.setattr(_predict_nodes, "log_integrals", watched)
    monkeypatch.setattr(joint_model, "log_integrals", watched, raising=False)
    getattr(prediction, asked)(500.0)
    assert powers == ({0.0, 1.0} if asked == "hf" else {0.0})


def test_a_rough_laplace_prediction_says_so():
    # Six varying parameters are past the grid: 0.11% out for a new item
    # at 1.0, under 0.03% for one with readings
    model = knots_at()
    with pytest.warns(UserWarning, match="more than 0.1% out") as caught:
        model.ff([1.0])
    assert len(caught) == 1 and caught[0].filename == __file__
    assert "varying=" in str(caught[0].message)
    readings = {0.0: 3.6, 0.5: 4.2, 1.0: 4.6}
    no_warnings(model.ff, [1.5, 2.0], markers=readings, given=1.0)
