"""Marker readings known as a range in the joint models: below a limit of
detection, off the end of a scale, rounded.

The likelihood is held against a dense grid's, and against its closed form
where the marker does not act on the lifetime; the chance of a range against
60 digits; a fit against that of the readings themselves; a prediction
against a dense grid's."""

import copy

import autograd
import mpmath
import numpy as np
import pytest
from scipy.special import ndtr

from surpyval import (
    ItemLifetime,
    JointPH,
    SurpyvalData,
    Weibull,
    WeibullJointAFT,
    WeibullJointPH,
)
from surpyval.degradation import LinearPath, QuadraticPath, SplinePath
from surpyval.tests._helpers import no_warnings, quietly
from surpyval.tests.univariate.joint.test_joint_extensions import (
    KINDS,
    _brute_force_neg_ll,
    _split,
)
from surpyval.univariate.joint import _likelihood
from surpyval.univariate.joint._ranges import log_between
from surpyval.univariate.joint.joint_ph import search_space

INF = np.inf


# -- the chance of a range ---------------------------------------------------


def _exact(a, b):
    with mpmath.workdps(60):
        a, b = mpmath.mpf(a), mpmath.mpf(b)
        if a + b > 0:
            a, b = -b, -a
        root = mpmath.sqrt(2)
        chance = (mpmath.erfc(-b / root) - mpmath.erfc(-a / root)) / 2
        return float(mpmath.log(chance))


@pytest.mark.parametrize(
    "a, width",
    [
        (-0.3, 1.0),
        (0.0, 1e-9),
        (2.0, 1e-3),
        (2.0, 1.1e-3),
        (-30.0, 5.0),
        (30.0, 5.0),
        (25.0, 1e-4),
        (-37.0, 80.0),
        (8.0, 1e5),
    ],
)
def test_the_chance_of_a_range(a, width):
    found = float(log_between(a, a + width))
    assert found == pytest.approx(_exact(a, a + width), rel=1e-11, abs=1e-14)


def test_the_slopes_of_the_chance_of_a_range():
    def f(v):
        return log_between(v[0], v[1])

    h = 1e-5
    steps = h * np.eye(2)
    slope = autograd.grad(f)
    for at in ([0.3, 0.9], [-8.0, -7.0], [6.0, 1e6], [-1e6, 1.0]):
        at = np.array(at)
        by_steps = [(f(at + s) - f(at - s)) / (2 * h) for s in steps]
        np.testing.assert_allclose(slope(at), by_steps, atol=2e-5)
    at = np.array([0.3, 0.9])
    by_steps = [(slope(at + s) - slope(at - s)) / (2 * h) for s in steps]
    np.testing.assert_allclose(autograd.hessian(f)(at), by_steps, atol=1e-7)


# -- the likelihood ----------------------------------------------------------


def _weights(model, readings, points=641):
    """``(log_w, survival)`` on a dense grid of an item's level and slope: the
    log of its weights with the ``readings``, and its survival to an age."""
    p = dict(zip(model.parameter_names, model.params))
    z, dz = np.linspace(-8.0, 8.0, points, retstep=True)
    z0, z1 = (v.ravel() for v in np.meshgrid(z, z, indexing="ij"))
    r = p["corr_a_b"]
    level = p["a"] + p["sd_a"] * z0
    slope = p["b"] + p["sd_b"] * (r * z0 + np.sqrt(1 - r**2) * z1)
    log_w = -(z0**2 + z1**2) / 2 + np.log(dz**2 / (2 * np.pi))
    sd = p["sd_noise"]
    for age, y in readings.items():
        m = level + slope * age
        if isinstance(y, tuple):
            low, high = ((end - m) / sd for end in y)
            chance = np.where(
                low + high > 0,
                ndtr(-low) - ndtr(-high),
                ndtr(high) - ndtr(low),
            )
            log_w = log_w + np.log(np.maximum(chance, 1e-300))
        else:
            log_w = log_w - ((y - m) / sd) ** 2 / 2
            log_w = log_w - np.log(sd * np.sqrt(2 * np.pi))
    v, dv = np.polynomial.legendre.leggauss(40)
    v, dv = (v + 1) / 2, dv / 2

    def survival(t):
        s = t * v**4
        weight = dv * 4 * t * v**3
        h0 = p["beta"] / p["alpha"] * (s / p["alpha"]) ** (p["beta"] - 1)
        # (a slope at a time: the ages of each)
        H = np.zeros(level.size)
        for s_j, w_j, h_j in zip(s, weight, h0):
            m = level + slope * s_j - model.marker_reference
            H += w_j * h_j * np.exp(p["marker_effect"] * m)
        return np.exp(-H)

    return log_w, survival


def test_the_likelihood_is_a_dense_grid_integral():
    # Of every kind of item, of all but two of which a reading is a range
    markers = [dict(m) for m in KINDS["markers"]]
    markers[0] |= {0: (-INF, 3.2), 60: (-INF, 3.2)}
    markers[1] |= {450: (5.0, INF)}
    markers[3] = {0: (-INF, 2.3), 90: (2.5, 3.5), 180: (2.5, 3.5)}
    markers[4] |= {160: (3.25, 3.35)}
    markers[5] = {0: (-INF, 3.2), 200: (-INF, 3.2)}
    markers[6] |= {60: (0.0, 12.0)}
    data = {**KINDS, "markers": markers}
    model = _split(90.0)
    f, u, _ = search_space(model, **data)
    with np.errstate(divide="ignore"):
        brute = _brute_force_neg_ll(model, data)
        numbers = [
            {a: y for a, y in m.items() if not isinstance(y, tuple)}
            for m in markers
        ]
        without = _brute_force_neg_ll(model, {**data, "markers": numbers})
    print(brute, without)
    assert float(f(u)) == pytest.approx(brute, abs=2e-4)
    assert brute - without > 1.0


def _one(reading, **outcome):
    """One item, read once at 100, and fifty others with numbers."""
    rng = np.random.default_rng(3)
    items = [ItemLifetime("one", markers={100: reading}, **outcome)]
    for k in range(50):
        level, slope = 3 + 0.5 * rng.normal(), 0.0025 + 0.001 * rng.normal()
        life = float(1300 * rng.weibull(1.5)) + 1.0
        ages = np.arange(0.0, min(life, 900.0), 100.0)
        read = level + slope * ages + 0.3 * rng.normal(size=ages.size)
        event = "observed" if life < 900 else "right_censored"
        items.append(
            ItemLifetime(
                k,
                markers=dict(zip(ages, read)),
                event_type=("AB"[k % 2] if life < 900 else None),
                **{event: min(life, 900.0)},
            )
        )
    return items


@pytest.mark.parametrize("kind", ["PH", "AFT", "causes"])
@pytest.mark.parametrize(
    "reading", [(-INF, 2.8), (3.9, INF), (2.5, 3.5), (3.0, 3.01)]
)
def test_one_reading_of_a_marker_that_does_not_matter(kind, reading):
    # With no effect of the marker the lifetime tells nothing of the path,
    # and one reading's value is normal: what the range adds to the
    # log-likelihood is the log of its chance
    fitter = WeibullJointAFT if kind == "AFT" else WeibullJointPH
    items = _one(reading, observed=400, event_type="A")
    if kind != "causes":
        items = [i.clone(event_type=None) for i in items]
    model = quietly(fitter.fit, SurpyvalData.from_items(items[1:]))
    p = dict(zip(model.parameter_names, model.params))
    p |= {name: 0.0 for name in p if "marker_effect" in name}
    model = model.with_params([p[n] for n in model.parameter_names])
    sd = np.sqrt(
        p["sd_a"] ** 2
        + (100 * p["sd_b"]) ** 2
        + 200 * p["corr_a_b"] * p["sd_a"] * p["sd_b"]
        + p["sd_noise"] ** 2
    )
    low, high = ((end - p["a"] - 100 * p["b"]) / sd for end in reading)
    chance = np.log(ndtr(high) - ndtr(low))

    def value(first):
        every = [first, *items[1:]]
        f, u, _ = search_space(
            model,
            x=[i.value for i in every],
            c=[int(i.outcome == "right_censored") for i in every],
            e=[i.event_type for i in every] if kind == "causes" else None,
            markers=[i.markers or {} for i in every],
        )
        return -float(f(u))

    added = value(items[0]) - value(items[0].clone(markers=None))
    assert added == pytest.approx(chance, abs=2e-5)


def test_an_item_whose_low_readings_cut_it_off_sharply_takes_more_points(full):
    # All read below the limit, with little noise: the integrand falls to 0
    # over a tenth of what is not known of the item, which 15 points a
    # parameter see too little of
    p = dict(zip(full.parameter_names, full.params)) | {"sd_noise": 0.08}
    model = full.with_params([p[n] for n in full.parameter_names])
    readings = dict.fromkeys(np.arange(0.0, 700.0, 100.0), (-INF, 2.6))
    arrays = _likelihood.JointArrays.build(
        *([1.0], [700.0], [0.0], [0.0], np.zeros((1, 0))),
        [np.array(list(readings))],
        [np.array(list(readings.values()))],
    )
    theta = _likelihood.numeric_theta(model._theta())
    lik = model._likelihood_model()
    at, found, placed = _likelihood.settled_nodes(
        theta, lik, arrays, (None, None)
    )
    few = _likelihood.adaptive_nodes(*found[0], 15), None
    by_few = _likelihood._log_likelihoods(theta, at, arrays, few)[0]
    # (the chance of the readings, times that of running on to 700)
    log_w, survival = _weights(model, readings)
    exact = np.log(np.exp(log_w) @ survival(700.0))
    assert at.points[0] > 15
    assert -placed.value == pytest.approx(exact, abs=2e-5)
    assert abs(by_few[0] - exact) > 2e-4


# (three varying parameters take 25 points at most: with half the noise the
# likelihood is off by some 1e-4 itself, and with a quarter by 1e-2)
@pytest.mark.parametrize(
    "varying, noise, off", [(2, 1.0, 1e-5), (2, 0.25, 1e-5), (3, 0.5, 1e-3)]
)
def test_the_gradient_of_the_likelihood_with_ranges(varying, noise, off):
    from surpyval.univariate.joint._even import even_nodes
    from surpyval.univariate.joint._gradient import neg_ll_gradient
    from surpyval.univariate.joint.joint_ph import likelihood_parts

    data = _fleet(3.2, n=12)
    rows = data._markers_by_row()
    fitter, name = WeibullJointPH, "sd_noise"
    if varying == 3:
        rng = np.random.default_rng(3)
        level = rng.normal(size=12)
        rows = [
            {"wear": r, "oil": {a: b + rng.normal() for a in r}}
            for r, b in zip(rows, level)
        ]
        fitter, name = (
            JointPH(
                Weibull,
                {"wear": LinearPath, "oil": LinearPath},
                varying=("wear.a", "wear.b", "oil.a"),
            ),
            "wear.sd_noise",
        )
    model = quietly(fitter.fit, data.x, c=data.c, markers=rows)
    p = dict(zip(model.parameter_names, model.params))
    p[name] *= noise
    model = model.with_params([p[n] for n in model.parameter_names])
    lik, arrays, u = likelihood_parts(model, x=data.x, c=data.c, markers=rows)
    assert 0 < arrays.ranged.sum() < len(arrays.w)

    theta = lik.layout.unpack(u)
    at, found, _ = _likelihood.settled_nodes(theta, lik, arrays, (None, None))
    # (some items take 15 points a parameter, others more, evenly apart)
    assert (at.points == 15).any() and (at.points > 15).any()
    free = [(None, None)] * u.size
    slope = neg_ll_gradient(
        u, lik.layout.unpack, at, arrays, found, np.ones(u.size), free
    )
    # Against differences of the likelihood by a dense grid that stays put
    ends = arrays.T, arrays.d, arrays.U
    dense = even_nodes(
        theta, at, arrays, found[0], {2: 129, 3: 45}[varying], ends
    )

    def value(v):
        return float(_likelihood.neg_ll(v, at, arrays, (dense, None)))

    # (the slope's parameters are a thousandth of the others)
    size = np.where(np.abs(u) < 0.01, 1e-3, 1.0)
    by_steps = [
        (value(u + e) - value(u - e)) / (2 * e.sum())
        for e in np.diag(1e-5 * size)
    ]
    np.testing.assert_allclose(slope * size, by_steps * size, atol=off)


# -- the fit -----------------------------------------------------------------


def _units(n=100, seed=8):
    """``n`` units read every 100 days from new to 1,000 or their failure,
    ``[(end, failed, {age: reading})]``."""
    rng = np.random.default_rng(seed)
    s = np.arange(0.0, 1001.0)
    out = []
    for _ in range(n):
        level = 3.0 + 0.5 * rng.standard_normal()
        slope = (2.5 + 1.2 * rng.standard_normal()) / 1000.0
        hazard = 1.5 / 1300.0 * np.sqrt(np.maximum(s, 0.5) / 1300.0)
        H = np.cumsum(hazard * np.exp(1.1 * (level - 3.0 + slope * s)))
        life = float(np.interp(rng.exponential(), H, s, right=1001.0))
        end = min(life, 1000.0)
        ages = np.arange(0.0, end, 100.0)
        read = level + slope * ages + 0.3 * rng.standard_normal(ages.size)
        out.append((end, life <= 1000.0, dict(zip(ages, read))))
    return out


def _fleet(limit=None, as_range=True, change=None, **kwargs):
    """The units of :func:`_units`, their readings below ``limit`` a range up
    to it (or the limit), or each as ``change`` makes it."""

    def seen(y):
        if change is not None:
            return change(y)
        if limit is None or y >= limit:
            return y
        return (-INF, limit) if as_range else limit

    return SurpyvalData.from_items(
        [
            ItemLifetime(
                k,
                markers={a: seen(y) for a, y in readings.items()},
                **{"observed" if failed else "right_censored": end},
            )
            for k, (end, failed, readings) in enumerate(_units(**kwargs))
        ]
    )


def _off(model, other):
    """How far ``model``'s parameters are from ``other``'s, in ``other``'s
    standard errors, by name."""
    names = other.parameter_names
    apart = np.abs(model.params - other.params) / other.standard_errors()
    return dict(zip(names, apart))


def _surprise(model, other):
    """The same in standard errors of the difference: the readings that
    ``model`` was fitted to say less than ``other``'s, of the same units, and
    the variance of the difference is what they leave out (Hausman 1978)."""
    left_out = model.standard_errors() ** 2 - other.standard_errors() ** 2
    # (from two estimates it can come out too small, or below 0: at least a
    # quarter of a standard error, squared, is what a tenth of the readings
    # leave out)
    left_out = np.maximum(left_out, (other.standard_errors() / 4) ** 2)
    apart = np.abs(model.params - other.params) / np.sqrt(left_out)
    return dict(zip(other.parameter_names, apart))


@pytest.fixture(scope="module")
def full():
    return quietly(WeibullJointPH.fit, _fleet(), marker_reference=3.0)


def test_a_limit_as_a_range_gives_the_fit_of_the_readings(full):
    model = no_warnings(WeibullJointPH.fit, _fleet(3.4), marker_reference=3.0)
    off = _surprise(model, full)
    wrong = quietly(
        WeibullJointPH.fit, _fleet(3.4, as_range=False), marker_reference=3.0
    )
    far = _off(wrong, full)
    print(off, far)
    assert max(off.values()) < 3.5
    # (the limit itself in their place)
    assert far["a"] > 2.0 and far["sd_a"] > 3.0


def test_readings_rounded_to_a_half(full):
    def rounded(y):
        middle = np.round(2 * y) / 2
        return (middle - 0.25, middle + 0.25)

    model = no_warnings(
        WeibullJointPH.fit, _fleet(change=rounded), marker_reference=3.0
    )
    off = _off(model, full)
    assert max(off.values()) < 0.5


@pytest.mark.parametrize("which", ["wide", "narrow"])
def test_a_range_that_says_nothing_or_everything_changes_nothing(which, full):
    # A range far wider than the noise is as good as no reading, and one far
    # narrower as good as a number
    units = _units()
    items, others = [], []
    for k, (end, failed, readings) in enumerate(units):
        outcome = {"observed" if failed else "right_censored": end}
        extra = dict(readings)
        if which == "wide":
            extra |= {50.0: (-3.0, 12.0)} if end > 50 else {}
        else:
            extra = {a: (y - 5e-5, y + 5e-5) for a, y in readings.items()}
        items.append(ItemLifetime(k, markers=extra, **outcome))
        others.append(ItemLifetime(k, markers=readings, **outcome))
    model = no_warnings(
        WeibullJointPH.fit, SurpyvalData.from_items(items), marker_reference=3
    )
    off = _off(model, full)
    assert max(off.values()) < 2e-3
    gained = model.log_likelihood - full.log_likelihood
    if which == "narrow":
        gained -= sum(len(r) for _, _, r in units) * np.log(1e-4)
    assert gained == pytest.approx(0.0, abs=5e-3)


def test_a_reading_of_little_information_does_no_harm():
    # 2.0 to 9.0 for a marker of 3 and a noise of 0.3
    units = _units(n=60, seed=9)
    ends = [{"observed" if f else "right_censored": e} for e, f, _ in units]
    first = [
        ItemLifetime(k, markers=readings, **end)
        for k, ((_, _, readings), end) in enumerate(zip(units, ends))
    ]
    out = {}
    for name, extra in (("without", None), ("with", (2.0, 9.0))):
        items = [
            (
                item.update_markers(50.0, extra)
                if extra and item.value > 50 and item.markers[0.0] > 3.0
                else item
            )
            for item in first
        ]
        out[name] = no_warnings(
            WeibullJointPH.fit,
            SurpyvalData.from_items(items),
            marker_reference=3.0,
        )
    off = _off(out["with"], out["without"])
    assert max(off.values()) < 0.02


def test_every_part_of_the_model_takes_ranges():
    # Two varying of a curve's three, a spline, the accelerated life, failure
    # modes, and a covariate on both parts: each near the fit of the numbers
    data, seen = _fleet(), _fleet(2.9)
    for fitter in (
        JointPH(Weibull, QuadraticPath, varying=("a", "b")),
        JointPH(Weibull, SplinePath(knots=[400.0]), varying=("level", "rate")),
        WeibullJointAFT,
        JointPH(Weibull, LinearPath, link=("value", "slope")),
    ):
        numbers = quietly(fitter.fit, data, marker_reference=3.0)
        model = quietly(fitter.fit, seen, marker_reference=3.0)
        assert model.covariance is not None
        off = _surprise(model, numbers)
        assert max(off.values()) < 3.5


def test_two_markers_one_with_a_limit():
    rng = np.random.default_rng(11)
    out = {}
    units = _units(n=70, seed=10)
    second = [
        {a: 10 + 1.0 * b + 0.5 * rng.normal() for a in readings}
        for (_, _, readings), b in zip(units, rng.normal(size=70))
    ]
    fitter = JointPH(
        Weibull,
        {"wear": LinearPath, "oil": LinearPath},
        varying=("wear.a", "oil.a"),
    )
    for limit in (None, 9.5):
        items = SurpyvalData(
            [end for end, _, _ in units],
            c=[0 if failed else 1 for _, failed, _ in units],
            i=range(70),
            m={
                "wear": {k: r for k, (_, _, r) in enumerate(units)},
                "oil": {
                    k: {
                        a: (-INF, limit) if limit and y < limit else y
                        for a, y in r.items()
                    }
                    for k, r in enumerate(second)
                },
            },
        )
        reference = {"wear": 3.0, "oil": 10.0}
        out[limit] = quietly(fitter.fit, items, marker_reference=reference)
    off = _surprise(out[9.5], out[None])
    assert max(off.values()) < 3.5


# -- predictions -------------------------------------------------------------


def _by_grid(model, readings, u, x):
    """The chance of running on to each of ``x`` from ``u`` by a dense grid
    over the level and the slope."""
    log_w, survival = _weights(model, readings)
    w = np.exp(log_w - log_w.max())
    now = w @ survival(u)
    return np.array([w @ survival(t) / now for t in x])


@pytest.mark.parametrize(
    "readings",
    [
        {0.0: (-INF, 2.8), 100.0: (-INF, 2.8), 200.0: (-INF, 2.8)},
        {0.0: 2.9, 100.0: (4.0, INF), 200.0: (4.0, INF)},
        {0.0: (2.5, 3.5), 200.0: 3.4},
    ],
)
def test_a_prediction_is_a_dense_grid_integral(full, readings):
    prediction = full.predict(markers=readings, given=300.0)
    assert prediction.markers == readings
    x = np.array([301.0, 600.0, 1000.0])
    found = no_warnings(prediction.sf, x)
    expected = _by_grid(full, readings, 300.0, x)
    np.testing.assert_allclose(found, expected, atol=2e-5)
    lower, upper = prediction.cb(600.0)
    assert lower < found[1] < upper


@pytest.mark.parametrize("effect", [-2.0, 1.1, 4.0])
def test_a_prediction_with_little_noise_is_a_dense_grid_integral(full, effect):
    # (the ranges cut the integrand off over a tenth of its width)
    p = dict(zip(full.parameter_names, full.params))
    p |= {"sd_noise": 0.05, "marker_effect": effect}
    model = full.with_params([p[n] for n in full.parameter_names])
    x = np.array([370.0, 550.0, 950.0])
    for ages, last in (((0.0, 100.0, 200.0), {}), ((0.0,), {200.0: 3.1})):
        readings = dict.fromkeys(ages, (-INF, 2.8)) | last
        found = no_warnings(model.sf, x, markers=readings, given=350.0)
        expected = _by_grid(model, readings, 350.0, x)
        np.testing.assert_allclose(1 - found, 1 - expected, rtol=1e-4)


def test_a_prediction_from_low_readings_is_not_that_from_the_limit(full):
    ages = (0.0, 100.0, 200.0)
    found, at_limit = (
        float(full.predict(markers=dict.fromkeys(ages, y), given=300).sf(600))
        for y in ((-INF, 2.8), 2.8)
    )
    assert found > at_limit + 0.005


def test_a_prediction_saves_its_ranges(full):
    import json

    readings = {0.0: (-INF, 2.8), 100.0: 2.9}
    prediction = full.predict(markers=readings, given=100.0)
    saved = json.loads(json.dumps(prediction.to_dict(), allow_nan=False))
    assert saved["markers"] == [[0.0, [None, 2.8]], [100.0, 2.9]]
    item = ItemLifetime("A", right_censored=100, markers=readings)
    assert float(full.predict(item).sf(200.0)) == float(prediction.sf(200.0))


# -- what is refused ---------------------------------------------------------


def test_what_takes_no_ranges_says_so_and_what_to_do(full):
    data = _fleet(2.8)
    with pytest.raises(ValueError, match='fit with how="MLE"'):
        WeibullJointPH.fit(data, how="two-stage")
    with pytest.raises(ValueError, match="use integration='grid'"):
        WeibullJointPH.fit(data, integration="laplace")
    four = JointPH(Weibull, {"wear": LinearPath, "oil": LinearPath})
    rows = [{"wear": r, "oil": r} for r in data._markers_by_row()]
    with pytest.raises(ValueError, match=r"name up to 3 in varying=\(...\)"):
        four.fit(data.x, c=data.c, markers=rows)
    # (and a prediction by a model fitted to numbers)
    many = copy.copy(full)
    many.varying = ["a", "b", "c", "d"]
    with pytest.raises(ValueError, match="Fit with up to 3 of them varying"):
        many.predict(markers={0.0: (-INF, 2.8)}, given=0.0)
    # (with too few readings of a value to see how the paths differ)
    items = [
        ItemLifetime(k, observed=100 + k, markers={0: 3.0, 50: (-INF, 2.8)})
        for k in range(20)
    ]
    with pytest.raises(ValueError, match="0 item.*known only to be below a"):
        WeibullJointPH.fit(SurpyvalData.from_items(items))
