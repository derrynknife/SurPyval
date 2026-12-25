"""The chance of each failure mode for a running item: a joint model's
``predict(...).cif(x, mode)``, its bounds and its saved form.

The checks: the modes' chances and the survival add to 1; with the marker
effects 0 they are ``ParametricCompetingRisks``' incidences from the age
now; they agree with a brute-force two-dimensional integral over the
item's path from the model's parameters alone; the bounds hold the
estimate and stay in (0, 1); the saved prediction carries them; and the
calls refuse what they cannot do, saying what to use. The calibration of
the bounds is ``tests/calibration/test_coverage_joint_cif.py``; the R
``JM`` comparison is ``tests/reference/test_joint_cif.py``.
"""

import json
import warnings

import numpy as np
import pytest

from surpyval import (
    JointPH,
    ParametricCompetingRisks,
    SurpyvalData,
    Weibull,
    WeibullJointPH,
)
from surpyval.degradation import LinearPath, SplinePath
from surpyval.tests._helpers import no_warnings, quietly
from surpyval.tests.univariate.joint._fleet import simulate_causes
from surpyval.tests.univariate.joint.test_joint_causes import (
    _model,
    _simpson,
    _with_params,
)
from surpyval.univariate.joint import joint_model
from surpyval.univariate.joint._likelihood import (
    _path_params,
    cause_thetas,
    log_cause_fails_between,
    log_each_cause_fails_between,
    log_hazard,
)

#: An item read four times, still running at 400.
ITEM = {
    "markers": {0.0: 3.1, 120.0: 3.4, 240.0: 3.6, 360.0: 3.9},
    "given": 400.0,
}
X = np.array([100.0, 400.0, 450.0, 600.0, 900.0, 1500.0])


@pytest.fixture(scope="module")
def model():
    return _model()


@pytest.fixture(scope="module")
def pred(model):
    return model.predict(**ITEM)


def test_the_chances_and_the_survival_add_to_one(model, pred):
    every = sum(pred.cif(X, mode) for mode in model.causes)
    assert np.max(np.abs(every + pred.sf(X) - 1.0)) <= 1e-10
    assert np.allclose(pred.total_cif(X), pred.ff(X), rtol=0, atol=0)
    assert np.allclose(pred.cif(X), pred.ff(X), rtol=0, atol=0)


def test_no_chance_up_to_the_age_now(model, pred):
    for mode in model.causes:
        assert np.all(pred.cif(X[X <= 400.0], mode) == 0.0)
        assert np.all(np.diff(pred.cif(X, mode)) >= 0)
    assert pred.cif(450.0, "bearing").shape == ()
    assert pred.cif([[450.0, 600.0]], "seal").shape == (1, 2)


def test_with_no_marker_effects_it_is_parametric_competing_risks(model):
    """With the marker effects 0 the modes' hazards do not depend on the
    path: each chance is ``ParametricCompetingRisks``' cumulative
    incidence from the age now, ``(CIF_k(x) - CIF_k(u)) / S(u)``."""
    flat = _with_params(
        model, **{"bearing: marker_effect": 0.0, "seal: marker_effect": 0.0}
    )
    p = dict(zip(flat.parameter_names, flat.params))
    crm = ParametricCompetingRisks.from_fitted(
        {
            cause: Weibull.from_params(
                [p[f"{cause}: alpha"], p[f"{cause}: beta"]]
            )
            for cause in flat.causes
        }
    )
    u = ITEM["given"]
    pred = flat.predict(**ITEM)
    after = X[X > u]
    for mode in flat.causes:
        expected = (crm.cif(after, mode) - crm.cif(u, mode)) / crm.sf(u)
        # 1.1e-11 relative is reached; 1e-9 leaves a margin
        assert pred.cif(after, mode) == pytest.approx(expected, rel=1e-9)


def _brute_force_cif(model, readings, u, x, cause):
    """The chance of failing by ``cause`` by each age of ``x``, from the
    model's parameters alone: a dense grid over the item's level and
    rate (121 points a dimension, 7 sds each way) weighted by the
    readings, the prior and the survival to ``u``; at each, the mode's
    hazard times the survival of both modes from ``u``, by Simpson's
    rule on 801 ages (the cumulative hazard to each by Simpson on the
    pairs before it)."""
    p = dict(zip(model.parameter_names, model.params))
    v0, v1, r = p["sd_a"] ** 2, p["sd_b"] ** 2, p["corr_a_b"]
    D = np.array([[v0, r * np.sqrt(v0 * v1)], [r * np.sqrt(v0 * v1), v1]])
    g0 = np.linspace(-7, 7, 121) * np.sqrt(v0)
    g1 = np.linspace(-7, 7, 121) * np.sqrt(v1)
    B0, B1 = (a.ravel() for a in np.meshgrid(g0, g1, indexing="ij"))
    b = np.stack([B0, B1], 1)
    log_prior = -0.5 * np.einsum("ni,ij,nj->n", b, np.linalg.inv(D), b)
    m0, m1 = p["a"] + B0, p["b"] + B1

    def hazard(c, t):
        t = np.atleast_1d(t)[None, :]
        alpha, beta = p[f"{c}: alpha"], p[f"{c}: beta"]
        h0 = (beta / alpha) * (t / alpha) ** (beta - 1)
        m = m0[:, None] + m1[:, None] * t
        return h0 * np.exp(
            p[f"{c}: marker_effect"] * (m - model.marker_reference)
        )

    def total(t):
        return sum(hazard(c, t) for c in model.causes)

    def cumhaz(lo, hi):
        s = np.linspace(lo, hi, 1001)
        return _simpson(total(s), s[1] - s[0])

    ages = np.array(list(readings), dtype=float)
    ys = np.array(list(readings.values()), dtype=float)
    resid = ys[None, :] - m0[:, None] - m1[:, None] * ages[None, :]
    log_w = log_prior - 0.5 * np.sum(resid**2, axis=1) / p["sd_noise"] ** 2
    log_w = log_w - cumhaz(0.0, u)
    w = np.exp(log_w - log_w.max())
    w = w / w.sum()
    out = []
    for hi in x:
        s = np.linspace(u, hi, 801)
        step = s[1] - s[0]
        h = total(s)
        pairs = (h[:, 0:-2:2] + 4 * h[:, 1:-1:2] + h[:, 2::2]) * step / 3
        H = np.concatenate([np.zeros((B0.size, 1)), np.cumsum(pairs, 1)], 1)
        even = s[::2]
        g = hazard(cause, even) * np.exp(-H)
        out.append(float(w @ _simpson(g, even[1] - even[0])))
    return np.array(out)


@pytest.mark.parametrize("moved", [False, True], ids=["fitted", "moved"])
def test_it_agrees_with_a_brute_force_integral(model, moved):
    if moved:
        # both modes following the marker, one of them down
        model = _with_params(
            model,
            **{
                "bearing: marker_effect": 1.4,
                "seal: marker_effect": -0.5,
                "seal: beta": 2.6,
                "corr_a_b": -0.5,
            },
        )
    pred = model.predict(**ITEM)
    after = np.array([450.0, 600.0, 900.0, 1500.0])
    for mode in model.causes:
        brute = _brute_force_cif(model, ITEM["markers"], 400.0, after, mode)
        assert pred.cif(after, mode) == pytest.approx(
            brute, rel=1e-3, abs=2e-5
        )


def _level_cif(shapes, effects, u, x, scales=(1000.0, 1000.0), sd=0.5):
    """The chances of failing by each of two modes from ``u`` by the ages
    ``x``, where the marker is level and only its level varies (standard
    deviation ``sd``): Gauss-Legendre's on short pieces of the log of age,
    the trapezoid's in the level."""
    z, dz = np.linspace(-8.0, 8.0, 801, retstep=True)
    w = np.exp(-(z**2) / 2) * dz / np.sqrt(2 * np.pi)
    ends = np.log(x)
    first = np.log(max(u, 1e-9))
    edges = np.union1d(np.linspace(first, ends.max(), 3001), ends)
    nodes, weights = np.polynomial.legendre.leggauss(8)
    half = np.diff(edges)[:, None] / 2
    log_s = edges[:-1, None] + half * (nodes + 1)
    power = [np.exp(b * (log_s - np.log(a))) for a, b in zip(scales, shapes)]
    out, running = 0.0, 0.0
    for z_i, w_i in zip(z, w):
        rise = [np.exp(sd * effect * z_i) for effect in effects]
        S = np.exp(-sum(r * p for r, p in zip(rise, power)))
        each = np.stack(
            [r * b * p * S for r, b, p in zip(rise, shapes, power)]
        )
        pieces = np.sum(each * half * weights, axis=2)
        so_far = np.concatenate([np.zeros((2, 1)), np.cumsum(pieces, 1)], 1)
        out = out + w_i * so_far[:, np.searchsorted(edges, ends)]
        H = sum(r * (u / a) ** b for r, a, b in zip(rise, scales, shapes))
        running += w_i * np.exp(-H)
    return out / running


@pytest.mark.parametrize("shape", [1.5, 8.0, 20.0, 50.0, 150.0])
@pytest.mark.parametrize("u, x", [(0.0, [900.0, 1500.0]), (500.0, [1200.0])])
def test_the_split_between_the_modes_with_a_large_shape(model, shape, u, x):
    # All the failures by such a mode come in a narrow peak, which the 15
    # ages of a whole piece passed by: 0.14 for 0.33 at a shape of 50
    moved = _two_modes(model, shape, 1.5)
    prediction = moved.predict(given=u)
    expected = _level_cif((shape, 1.5), (0.8, 0.5), u, x)
    for mode, chances in zip(("bearing", "seal"), expected):
        np.testing.assert_allclose(prediction.cif(x, mode), chances, atol=2e-6)


def _two_modes(
    model,
    bearing,
    seal,
    scales=(1000.0, 1000.0),
    effects=(0.8, 0.5),
    sd=0.5,
):
    """``model`` with a level marker, its level's standard deviation ``sd``,
    and modes of the shapes ``bearing`` and ``seal``."""
    values = dict.fromkeys(model.parameter_names, 0.0)
    values |= {"a": model.marker_reference, "sd_a": sd, "sd_b": 1e-9}
    values |= {"sd_noise": 0.3, "bearing: beta": bearing, "seal: beta": seal}
    for mode, scale, effect in zip(("bearing", "seal"), scales, effects):
        values |= {f"{mode}: alpha": scale, f"{mode}: marker_effect": effect}
    return model.with_params([values[n] for n in model.parameter_names])


@pytest.mark.parametrize(
    "shapes, scales, effects",
    [
        ((1.6, 29.2), (1000.0, 1201.0), (7.0, 0.07)),
        ((1.8, 7.0), (1000.0, 758.0), (3.54, 0.15)),
        ((1.5, 20.0), (1000.0, 900.0), (2.0, 0.0)),
    ],
)
@pytest.mark.parametrize("u", [0.0, 300.0])
def test_a_mode_keeps_its_share_at_late_ages(
    model, shapes, scales, effects, u
):
    # Once all have failed the hazard is that of the mode with the larger
    # shape, which hardly depends on the path: the nodes for such an age did
    # not see that the other's does. The chance was up to 0.027 out from an
    # age of 1,500 (the first model), and fell by 0.0096 between 3,000 and
    # 8,000 (the second)
    moved = _two_modes(model, *shapes, scales, effects, 1.0)
    x = np.array([600.0, 1000.0, 1500.0, 3000.0, 8000.0])
    prediction = moved.predict(given=u)
    chances = no_warnings(prediction.cif, x, "bearing")
    assert np.all(np.diff(chances) > -1e-5)
    expected = _level_cif(shapes, effects, u, x, scales, 1.0)[0]
    np.testing.assert_allclose(chances, expected, atol=1e-5)


@pytest.mark.parametrize(
    "shapes, scale, effects, x",
    [
        ((48.45, 5.94), 944.0, (7.89, 0.26), [600.0, 1000.0]),
        ((2.09, 1.51), 977.0, (5.27, 0.16), [1000.0, 1100.0]),
        ((6.17, 18.61), 875.0, (7.12, 0.36), [800.0, 900.0]),
    ],
)
def test_a_mode_that_the_marker_hardly_moves_beside_one_it_does(
    model, shapes, scale, effects, x
):
    # The points along the level were close together where the cumulative
    # hazard is 1, and the mode that hardly depends on it brought that about
    # far from where the other cuts the survival off: up to 2.1e-3 out, and
    # without a word
    moved = _two_modes(model, *shapes, (1000.0, scale), effects, 1.0)
    z, dz = np.linspace(-9.0, 9.0, 20001, retstep=True)
    w = np.exp(-(z**2) / 2) * dz / np.sqrt(2 * np.pi)
    H = sum(
        np.exp(effect * z) * (np.array(x)[:, None] / a) ** b
        for effect, a, b in zip(effects, (1000.0, scale), shapes)
    )
    found = no_warnings(moved.predict().sf, x)
    np.testing.assert_allclose(found, np.exp(-H) @ w, atol=1e-5)


def test_modes_that_the_marker_pulls_opposite_ways(model):
    # The one effect makes up for the other in the hazard of failing at all,
    # which hardly depends on the level; the modes' shares of it do. 3.8e-4
    # out on the nodes that do for the survival
    effects = (1.5, -1.5)
    moved = _two_modes(model, 2.0, 1.5, effects=effects, sd=1.0)
    x = np.array([300.0, 700.0, 1000.0, 1500.0, 3000.0])
    expected = _level_cif((2.0, 1.5), effects, 0.0, x, sd=1.0)
    for mode, chances in zip(("bearing", "seal"), expected):
        found = no_warnings(moved.predict().cif, x, mode)
        np.testing.assert_allclose(found, chances, atol=5e-6)


def test_a_path_whose_hazard_dies_away(model):
    # The marker holds the modes off as it rises, in the end for ever, but
    # not before all have failed. The expected chance is a dense grid's over
    # the level and the rate; the search for the age to place the nodes for
    # looked for it in the far tail
    moved = _with_params(
        model,
        **{
            "bearing: beta": 5.14,
            "seal: beta": 22.81,
            "bearing: alpha": 1000.0,
            "seal: alpha": 898.0,
            "bearing: marker_effect": -3.69,
            "seal: marker_effect": -0.02,
            "corr_a_b": -0.59,
        },
    )
    x = np.array([1100.0, 2000.0, 5000.0])
    chances = no_warnings(moved.predict(**ITEM).cif, x, "bearing")
    np.testing.assert_allclose(chances, 0.1135803, atol=5e-6)


def test_ages_together_with_a_large_shape_share_their_pieces(
    model, monkeypatch
):
    # Each age had pieces of its own about the one peak: 50 ages took ten
    # times as long as with ordinary shapes
    moved = _two_modes(model, 20.0, 1.5)
    x = np.linspace(30.0, 1500.0, 50)
    rows = []
    fails = joint_model.log_each_cause_fails_between

    def counted(thetas, path, params, arrays, lo, hi, centre):
        rows.append(len(lo))
        return fails(thetas, path, params, arrays, lo, hi, centre)

    monkeypatch.setattr(joint_model, "log_each_cause_fails_between", counted)
    prediction = moved.predict()
    chances = prediction.cif(x, "bearing")
    assert sum(rows) < 2 * len(x)
    expected = _level_cif((20.0, 1.5), (0.8, 0.5), 0.0, x)[0]
    np.testing.assert_allclose(chances, expected, atol=2e-6)
    apart = [prediction.cif(age, "bearing") for age in x[::7]]
    np.testing.assert_allclose(chances[::7], apart, atol=2e-6)


@pytest.mark.parametrize("shapes", [(8.0, 6.0), (15.0, 12.0), (45.0, 220.0)])
def test_ages_before_any_failure(model, shapes):
    # The hazard so far was lost to rounding, and each mode's share 0 / 0: nan
    moved = _two_modes(model, *shapes)
    prediction = moved.predict()
    x = np.array([1e-3, 1.0, 5.0, 50.0, 300.0, 600.0])
    ff = no_warnings(prediction.ff, x)
    assert np.all((ff >= 0.0) & (prediction.sf(x) <= 1.0))
    each = [no_warnings(prediction.cif, x, mode) for mode in moved.causes]
    assert np.all(np.isfinite(each)) and np.all(np.asarray(each) >= 0.0)
    np.testing.assert_allclose(np.sum(each, axis=0), ff, atol=1e-14)
    # few have failed: a mode's chance is its hazard so far, on average
    for shape, effect, chance in zip(shapes, (0.8, 0.5), each):
        hazard = (x / 1000.0) ** shape * np.exp((0.5 * effect) ** 2 / 2)
        few = ff < 1e-3
        np.testing.assert_allclose(chance[few], hazard[few], 2e-3, 1e-13)


def _dense_cif(model, x, step=0.05):
    """A new item's chances of failing by each mode by the ages ``x``: the
    trapezoid's over ages ``step`` apart of the model's own hazards along
    its paths, and 9 Gauss-Hermite points a path parameter."""
    theta, likelihood = model._theta(), model._likelihood_model()
    z, w = np.polynomial.hermite_e.hermegauss(9)
    z = np.stack(np.meshgrid(z, z), axis=-1).reshape(-1, 2)
    w = np.outer(w, w).ravel() / w.sum() ** 2
    item = model._item_arrays(np.ones(1), np.zeros((1, 0)), *np.zeros((2, 0)))
    # (only the first two parameters are moved off their means)
    L = np.asarray(theta["L"])
    b = theta["mu"][list(model._layout.varying)] + z @ L[:, :2].T
    paths = np.asarray(_path_params(theta, model._layout, item.Z, b[None]))
    s = np.arange(round(max(x) / step) + 1) * step
    s[0] = 1e-6 * step
    h = np.exp(
        [
            log_hazard(
                cause, likelihood.path, paths, item, s[None], likelihood.centre
            )[0]
            for cause in cause_thetas(theta, model._layout)
        ]
    )
    every = h.sum(axis=0)
    H = np.cumsum((every[:, 1:] + every[:, :-1]) / 2 * step, axis=1)
    f = h * np.exp(-np.concatenate([np.zeros((len(w), 1)), H], axis=1))
    G = np.cumsum((f[..., 1:] + f[..., :-1]) / 2 * step, axis=2)
    last = np.round(np.asarray(x) / step).astype(int) - 1
    return np.einsum("j,cjt->ct", w, G[:, :, last])


@pytest.mark.parametrize(
    "path, options",
    [
        (LinearPath, {"lag": 830.0}),
        (
            LinearPath,
            {"link": "cumulative", "lag": 450.0, "weight": ("window", 400.0)},
        ),
        (SplinePath(knots=[830.0], boundary=(0.0, 1500.0)), {}),
    ],
    ids=["lag", "window", "knot"],
)
def test_a_kink_in_the_peak_of_a_mode(path, options):
    # The hazard turns at 830 (850 for the window), among the failures of a
    # mode of shape 50 and scale 900: the pieces about them are split there
    data = SurpyvalData.from_items(simulate_causes(30, seed=3)[0])
    fit = quietly(JointPH(Weibull, path, **options).fit, data)
    values = dict.fromkeys(fit.parameter_names, 0.0)
    values |= {name: 1e-9 for name in values if name.startswith("sd_")}
    values |= {"sd_noise": 0.3, "bearing: alpha": 900.0, "seal: alpha": 1500.0}
    values |= {"bearing: beta": 50.0, "seal: beta": 1.5}
    if "level" in values:
        values |= {"level": 4.0, "rate": 0.002, "s1": 0.004, "sd_level": 0.3}
    else:
        values |= {"a": 4.0, "b": 0.004, "sd_a": 0.3, "sd_b": 0.001}
    per_day = 400.0 if "weight" in options else 1.0
    effect = fit.parameter_names[-1].removeprefix("seal: ")
    values |= {f"bearing: {effect}": 0.8 / per_day}
    values |= {f"seal: {effect}": 0.5 / per_day}
    model = fit.with_params([values[n] for n in fit.parameter_names])
    x = [850.0, 1000.0]
    prediction = model.predict()
    got = [prediction.cif(x, mode) for mode in model.causes]
    np.testing.assert_allclose(got, _dense_cif(model, x), atol=1e-5)


def test_the_bounds_hold_the_estimate(model, pred):
    after = np.array([450.0, 600.0, 900.0, 1500.0])
    for mode in model.causes:
        est = pred.cif(after, mode)
        band = pred.cb(after, on="cif", mode=mode)
        assert band.shape == (4, 2)
        assert np.all(band[:, 0] < est) and np.all(est < band[:, 1])
        assert np.all((band > 0) & (band < 1))
        lower = pred.cb(after, on="cif", mode=mode, bound="lower")
        assert lower == pytest.approx(
            pred.cb(after, on="cif", mode=mode, alpha_ci=0.1)[:, 0]
        )
    before = pred.cb([100.0, 400.0], on="cif", mode="seal")
    assert np.all(before == 0.0)
    # no mode: the bounds on ff
    assert np.allclose(pred.cb(after, on="cif"), pred.cb(after, on="ff"))


def test_the_bounds_are_the_delta_method_on_the_cifs_scale(model, pred):
    """The width on ``log(-log(1 - cif))``, by central differences of
    the estimate in each parameter, the nodes placed afresh: as the
    autograd derivative with the nodes held, to 1%."""
    from scipy.stats import norm

    x = np.array([900.0])
    est = np.asarray(model.params, dtype=float)
    keep = model._estimated
    cov = model.covariance()[np.ix_(keep, keep)]
    names = np.array(model.parameter_names)[keep]
    grads = []
    for j, name in enumerate(names):
        h = 1e-5 * max(abs(est[keep][j]), 1e-3)
        values = []
        for sign in (1.0, -1.0):
            moved = _with_params(model, **{name: est[keep][j] + sign * h})
            c = float(moved.predict(**ITEM).cif(x, "bearing")[0])
            values.append(np.log(-np.log1p(-c)))
        grads.append((values[0] - values[1]) / (2 * h))
    g = np.array(grads)
    se = float(np.sqrt(g @ cov @ g))
    c = float(pred.cif(x, "bearing")[0])
    centre = np.log(-np.log1p(-c))
    q = norm.ppf(0.975)
    expected = -np.expm1(-np.exp(centre + np.array([-q, q]) * se))
    assert pred.cb(x, on="cif", mode="bearing")[0] == pytest.approx(
        expected, rel=1e-2
    )


def test_the_saved_prediction_carries_the_modes(model, pred):
    d = pred.to_dict(x=[450.0, 900.0])
    json.dumps(d, allow_nan=False)
    assert set(d["cif"]) == {"bearing", "seal"}
    for mode in model.causes:
        entry = d["cif"][mode]
        assert entry["estimate"] == pytest.approx(
            pred.cif([450.0, 900.0], mode).tolist()
        )
        assert entry["lower"][1] < entry["estimate"][1] < entry["upper"][1]
    total = np.add(
        d["cif"]["bearing"]["estimate"], d["cif"]["seal"]["estimate"]
    )
    assert total + np.array(d["sf"]) == pytest.approx(1.0, abs=1e-10)


def test_a_model_of_one_way_of_failing(model):
    from surpyval.tests.univariate.joint._fleet import fleet

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        one = WeibullJointPH.fit(fleet(n=60, seed=5))
    p = one.predict(**ITEM)
    assert p.modes is None
    assert np.allclose(p.cif(X), p.ff(X))
    assert p.to_dict(x=[450.0])["cif"] is None
    with pytest.raises(ValueError, match="one way of failing"):
        p.cif(X, "bearing")
    with pytest.raises(ValueError, match="one way of failing"):
        p.cb(X, on="cif", mode="bearing")


def test_refusals_say_what_to_use(pred):
    with pytest.raises(ValueError, match="'mode' is one of"):
        pred.cif(500.0, "gearbox")
    with pytest.raises(ValueError, match="on='cif'"):
        pred.cb(500.0, on="sf", mode="seal")


def test_an_infinite_age_is_the_chance_of_ever_failing(model, pred):
    # It was nan, for want of a survival at an infinite age: now that sf(inf)
    # is the chance of never failing, the modes share the rest as they do at
    # every other age (test_joint_infinity.py has the values).
    ever = sum(pred.cif(np.inf, mode) for mode in model.causes)
    np.testing.assert_allclose(ever + pred.sf(np.inf), 1.0, rtol=1e-12)
    assert pred.cif(np.inf, "seal") >= pred.cif(1e3, "seal")
    assert np.isnan(pred.cif(np.nan, "seal"))


def test_every_mode_at_once_is_each_on_its_own(model):
    # The chance uses the first, the likelihood the second, on intervals
    # with and without a width
    kernel, theta = model._likelihood_model(), model._theta()
    lo = np.array([0.0, 200.0, 300.0, 400.0])
    hi = np.array([150.0, 380.0, 300.0, 9000.0])
    none = np.zeros(0)
    items = model._item_arrays(hi, np.zeros((1, 0)), none, none)
    b = 0.1 * np.arange(8.0).reshape(1, 4, 2) * np.array([1.0, 0.002])
    params = np.asarray(
        _path_params(
            theta, kernel.layout, items.Z, np.broadcast_to(b, (4, 4, 2))
        )
    )
    thetas = cause_thetas(theta, kernel.layout)
    at_once = log_each_cause_fails_between(
        thetas, kernel.path, params, items, lo, hi, kernel.centre
    )
    assert at_once.shape == (2, 4, 4)
    assert np.all(at_once[:, 2] == -np.inf)
    wide = [0, 1, 3]
    for k in range(2):
        items.e = np.full(4, k)
        alone = log_cause_fails_between(
            thetas, kernel.path, params, items, lo, hi, kernel.centre
        )
        np.testing.assert_allclose(
            at_once[k, wide], alone[wide], rtol=1e-13, atol=1e-13
        )


def test_ages_in_any_order_and_more_than_once(model, pred):
    # (past the age by which the item has failed they are worked out once)
    x = np.array([5e4, 600.0, 450.0, 3e4, 600.0, 1e5, 400.0])
    alone = np.array([float(pred.cif(age, "seal")) for age in x])
    np.testing.assert_allclose(pred.cif(x, "seal"), alone, rtol=1e-9)
