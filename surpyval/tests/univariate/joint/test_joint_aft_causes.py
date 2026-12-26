"""Failure modes in the accelerated joint model, ``WeibullJointAFT.fit(...,
e=)``: each mode with a clock of its own that the marker speeds up.

The checks: one mode is the model without modes exactly; two modes of one
clock and one law are the pooled model at twice the hazard; a mode the marker
does not follow factors out as a plain Weibull; every kind of item, of known
and unknown mode, agrees with an integral over a dense grid of paths written
here, on which a line's effective age is in closed form; so do the
predictions, each mode's chance and a survival that never reaches 0; and a
fleet simulated from the model gives its parameters back.
"""

import functools
import json
import pickle
import warnings

import numpy as np
import pytest

import surpyval
from surpyval import (
    ItemLifetime,
    JointAFT,
    SurpyvalData,
    Weibull,
    WeibullJointAFT,
)
from surpyval.tests.univariate.joint._fleet import CENTRE
from surpyval.tests.univariate.joint._multi_fleet import CENTRES
from surpyval.tests.univariate.joint.test_joint_causes import (
    KINDS,
    UNKNOWN,
    _arrays,
    _data,
    _one_mode,
    _with_params,
)
from surpyval.tests.univariate.joint.test_joint_marker_causes import (
    _data as _marker_data,
)
from surpyval.univariate.joint._likelihood import _running
from surpyval.univariate.joint.joint_ph import search_space

ITEM = dict(markers={0: 3.0, 60: 3.4, 120: 3.9, 180: 4.3}, given=200)
#: Parameters away from the fit's
MOVED = {
    "bearing: alpha": 1200.0,
    "bearing: beta": 1.4,
    "bearing: marker_effect": 1.0,
    "seal: alpha": 900.0,
    "seal: beta": 2.6,
    "seal: marker_effect": -0.4,
    "sd_noise": 0.4,
    "corr_a_b": -0.5,
}


@functools.cache
def _model():
    return WeibullJointAFT.fit(**_arrays(_data()), marker_reference=CENTRE)


# -- where the model of one kind of failure gives it ------------------------


def test_one_mode_is_the_model_without_modes_exactly():
    data = _arrays(_data(80, seed=4))
    e = [None if c else "wear" for c in data["c"]]
    one = WeibullJointAFT.fit(**dict(data, e=e))
    none = WeibullJointAFT.fit(**dict(data, e=None))
    assert one.causes is None
    np.testing.assert_array_equal(one.params, none.params)
    np.testing.assert_array_equal(one.covariance(), none.covariance())


def test_modes_of_one_clock_are_the_pooled_model():
    # Two modes with one law: twice the hazard, and a failure's mode a fair
    # coin
    model, data = _model(), _arrays(_data())
    alpha, beta, effect = 1800.0, 1.7, 0.6
    values = {}
    for mode in model.causes:
        values[f"{mode}: alpha"] = alpha
        values[f"{mode}: beta"] = beta
        values[f"{mode}: marker_effect"] = effect
    f, u, _ = search_space(_with_params(model, **values), **data)
    pooled = _one_mode(model, alpha * 2 ** (-1 / beta), beta, effect)
    g, v, _ = search_space(pooled, **dict(data, e=None))
    failures = float(np.sum(data["n"] * (data["c"] == 0)))
    assert float(f(u)) == pytest.approx(
        float(g(v)) + failures * np.log(2.0), rel=1e-10
    )


def test_a_mode_the_marker_does_not_follow_factors_out():
    model, data = _model(), _arrays(_data())
    values = {
        "bearing: alpha": 1700.0,
        "bearing: beta": 2.2,
        "bearing: marker_effect": 0.5,
        "seal: alpha": 2500.0,
        "seal: beta": 1.4,
        "seal: marker_effect": 0.0,
    }
    f, u, _ = search_space(_with_params(model, **values), **data)
    seal = np.array([label == "seal" for label in data["e"]])
    censored = dict(data, c=np.where(seal, 1, data["c"]), e=None)
    g, v, _ = search_space(_one_mode(model, 1700.0, 2.2, 0.5), **censored)
    weibull = Weibull.from_params([2500.0, 1.4])
    seal_ll = np.sum(
        np.where(seal, np.log(weibull.hf(data["x"])), 0.0)
        - weibull.Hf(data["x"])
    )
    assert float(f(u)) == pytest.approx(float(g(v)) - seal_ll, rel=1e-10)


# -- a dense grid ------------------------------------------------------------


class _Grid:
    """A model's functions on a dense grid of lines (121 points a varying
    parameter, 7 standard deviations each way), from its parameters alone.
    On the line ``m0 + m1 t`` a mode's clock has run ``A(t) = r (exp(k t) -
    1) / k`` by age ``t``, ``r = exp(effect (m0 - reference))`` and ``k =
    effect m1``."""

    def __init__(self, model):
        p = dict(zip(model.parameter_names, model.params))
        sds = np.array([p["sd_a"], p["sd_b"]])
        R = np.array([[1.0, p["corr_a_b"]], [p["corr_a_b"], 1.0]])
        D = R * np.outer(sds, sds)
        axes = [np.linspace(-7, 7, 121) * sd for sd in sds]
        b = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 2)
        self.log_prior = -0.5 * np.einsum(
            "ni,ij,nj->n", b, np.linalg.inv(D), b
        )
        self.log_prior -= np.log(2 * np.pi) + 0.5 * np.log(np.linalg.det(D))
        self.log_prior += np.log(np.prod([a[1] - a[0] for a in axes]))
        self.m0, self.m1 = p["a"] + b[:, 0], p["b"] + b[:, 1]
        self.p, self.model = p, model

    def clock(self, mode, t):
        """``(A, psi)`` at the ages ``t`` ``(T,)``: ``(grid, T)``."""
        effect = self.p[f"{mode}: marker_effect"]
        r = np.exp(effect * (self.m0 - self.model.marker_reference))[:, None]
        kt = effect * self.m1[:, None] * np.atleast_1d(t)[None, :]
        safe = np.where(np.abs(kt) < 1e-12, 1.0, kt)
        grown = np.where(np.abs(kt) < 1e-12, 1.0, np.expm1(kt) / safe)
        return r * np.atleast_1d(t) * grown, r * np.exp(kt)

    def hazard(self, mode, t):
        A, psi = self.clock(mode, t)
        alpha, beta = self.p[f"{mode}: alpha"], self.p[f"{mode}: beta"]
        return beta / alpha * (A / alpha) ** (beta - 1) * psi

    def survival(self, t):
        H = 0.0
        for mode in self.model.causes:
            A, _ = self.clock(mode, t)
            H = H + (A / self.p[f"{mode}: alpha"]) ** self.p[f"{mode}: beta"]
        return np.exp(-H)

    def fails(self, mode, lo, hi):
        """The chance of failing by ``mode`` in ``(lo, hi]``, by Simpson's
        rule on 2,001 ages, close together at ``lo``."""
        w = np.linspace(0.0, 1.0, 2001)
        s = lo + (hi - lo) * w**4
        g = np.zeros((self.m0.size, w.size))
        g[:, 1:] = self.hazard(mode, s[1:]) * self.survival(s[1:])
        g = g * 4 * (hi - lo) * w**3
        weight = np.ones(w.size)
        weight[1:-1:2], weight[2:-1:2] = 4.0, 2.0
        return g @ weight * w[1] / 3.0

    def readings(self, readings):
        ages = np.array(list(readings), dtype=float)
        ys = np.array(list(readings.values()), dtype=float)
        resid = ys - self.m0[:, None] - self.m1[:, None] * ages
        sd = self.p["sd_noise"]
        return -0.5 * np.sum(
            resid**2, axis=1
        ) / sd**2 - ages.size * np.log(np.sqrt(2 * np.pi) * sd)

    def mean(self, log_weight, values):
        top = log_weight.max()
        return np.log(np.exp(log_weight - top) @ values) + top

    def neg_ll(self, data):
        out = 0.0
        for k, (lo, hi) in enumerate(data["x"]):
            at = self.log_prior + self.readings(data["markers"][k])
            tl, tr = data["t"][k]
            entry = max(tl, 0.0)
            c, mode = data["c"][k], data["e"][k]
            modes = self.model.causes if mode is None else [mode]
            if c == 0:
                life = sum(self.hazard(m, lo)[:, 0] for m in modes)
                life = life * self.survival(lo)[:, 0]
            elif c == 1:
                life = self.survival(lo)[:, 0]
            else:
                start = lo if c == 2 else entry
                life = sum(self.fails(m, start, hi) for m in modes)
            ll = self.mean(at, life)
            known = np.ones(self.m0.size)
            if entry > 0:
                known = self.survival(entry)[:, 0]
            if np.isfinite(tr):
                known = known - self.survival(tr)[:, 0]
            out += data["n"][k] * (ll - self.mean(self.log_prior, known))
        return -out


@pytest.mark.parametrize("data", [KINDS, UNKNOWN], ids=["known", "unknown"])
@pytest.mark.parametrize("moved", [False, True], ids=["fitted", "moved"])
def test_every_kind_of_item_agrees_with_a_dense_grid(moved, data):
    model = _with_params(_model(), **MOVED) if moved else _model()
    f, u, _ = search_space(model, **data)
    # 9 rows, 12 items: to within 1e-5 an item
    assert float(f(u)) == pytest.approx(_Grid(model).neg_ll(data), abs=1.2e-4)


@pytest.mark.parametrize("row", [0, 3, 7], ids=["exact", "interval", "left"])
def test_an_unknown_mode_is_the_sum_of_the_known_ones(row):
    model = _model()
    each = []
    for label in (None, "bearing", "seal"):
        data = dict(KINDS, e=np.array(KINDS["e"]))
        data["e"][row] = label
        f, u, _ = search_space(model, **data)
        each.append(float(f(u)))
    unknown, bearing, seal = each
    assert np.exp(bearing - unknown) == pytest.approx(
        1.0 + np.exp(bearing - seal), rel=1e-9
    )


@pytest.mark.parametrize("moved", [False, True], ids=["fitted", "moved"])
def test_predictions_agree_with_a_dense_grid(moved):
    model = _with_params(_model(), **MOVED) if moved else _model()
    grid = _Grid(model)
    given = ITEM["given"]
    at = grid.log_prior + grid.readings(ITEM["markers"])
    now = grid.mean(at, grid.survival(given)[:, 0])
    p = model.predict(**ITEM)
    for t in (230.0, 400.0, 900.0):
        sf = np.exp(grid.mean(at, grid.survival(t)[:, 0]) - now)
        assert float(p.sf(t)) == pytest.approx(sf, rel=1e-5, abs=1e-7)
        falling = sum(grid.hazard(m, t)[:, 0] for m in model.causes)
        df = np.exp(grid.mean(at, falling * grid.survival(t)[:, 0]) - now)
        assert float(p.df(t)) == pytest.approx(df, rel=1e-4)
        chances = [float(p.cif(t, m)) for m in model.causes]
        for mode, chance in zip(model.causes, chances):
            want = np.exp(grid.mean(at, grid.fails(mode, given, t)) - now)
            assert chance == pytest.approx(want, rel=1e-4)
        assert sum(chances) == pytest.approx(float(p.ff(t)), rel=1e-9)


def test_an_item_may_never_fail_by_either_clock():
    # Markers that fall, with effects above 0, slow both clocks for good:
    # each has a last age, A(inf) = -r / k, that it never passes
    values = dict(MOVED, a=4.0, b=-0.01, sd_b=0.0005, corr_a_b=0.0)
    values["seal: marker_effect"] = 0.6
    model = _with_params(_model(), **values)
    grid = _Grid(model)
    H = 0.0
    for mode in model.causes:
        effect = grid.p[f"{mode}: marker_effect"]
        r = np.exp(effect * (grid.m0 - model.marker_reference))
        last = -r / (effect * grid.m1)
        beta = grid.p[f"{mode}: beta"]
        H = H + (last / grid.p[f"{mode}: alpha"]) ** beta
    want = np.exp(grid.mean(grid.log_prior, np.exp(-H)))
    p = model.predict()
    assert 0.05 < want < 0.95
    assert float(p.sf(np.inf)) == pytest.approx(want, rel=2e-3)
    ever = [float(p.cif(np.inf, m)) for m in model.causes]
    assert sum(ever) == pytest.approx(1.0 - float(p.sf(np.inf)), rel=1e-9)
    # a finite age far past the last failure is the same
    assert float(p.sf(1e8)) == pytest.approx(want, rel=2e-3)


# -- a fleet of its own -------------------------------------------------------

TRUTH = {
    "a": 3.0,
    "b": 1.0,
    "sd_a": 0.6,
    "sd_b": 0.5,
    "corr_a_b": 0.2,
    "sd_noise": 0.3,
    "bearing: alpha": 2.5,
    "bearing: beta": 2.0,
    "bearing: marker_effect": 0.5,
    "seal: alpha": 3.0,
    "seal: beta": 1.3,
    "seal: marker_effect": 0.0,
}


def _simulate(n, seed, follow=2.0, inspect=None):
    """``n`` items (ages in years) on lines, read monthly, failing by the
    first of two modes when its clock reaches a Weibull draw; with
    ``inspect``, found failed at the next inspection."""
    rng = np.random.default_rng(seed)
    t = TRUTH
    cross = t["corr_a_b"] * t["sd_a"] * t["sd_b"]
    D = [[t["sd_a"] ** 2, cross], [cross, t["sd_b"] ** 2]]
    m0, m1 = rng.multivariate_normal([t["a"], t["b"]], D, size=n).T
    lives = []
    for mode in ("bearing", "seal"):
        effect = t[f"{mode}: marker_effect"]
        used = rng.exponential(size=n) ** (1 / t[f"{mode}: beta"])
        used = used * t[f"{mode}: alpha"] / np.exp(effect * (m0 - CENTRE))
        k = effect * m1
        with np.errstate(all="ignore"):
            life = np.where(
                np.abs(k) < 1e-12,
                used,
                np.log(np.maximum(1 + k * used, 0.0)) / k,
            )
        lives.append(np.where(np.isfinite(life), life, np.inf))
    life, which = np.min(lives, axis=0), np.argmin(lives, axis=0)
    items = []
    for j in range(n):
        failed, end = life[j] <= follow, min(life[j], follow)
        outcome = {"observed" if failed else "right_censored": float(end)}
        if inspect is not None and failed:
            last = np.floor(life[j] / inspect) * inspect
            found = float(last + inspect)
            outcome = (
                {"interval_censored": [float(last), found]}
                if last > 0
                else {"left_censored": found}
            )
            end = last
        ages = np.arange(0.0, end + 1e-9, 1 / 12)
        y = m0[j] + m1[j] * ages + rng.normal(0, t["sd_noise"], ages.size)
        items.append(
            ItemLifetime(
                j,
                **outcome,
                event_type=("bearing", "seal")[which[j]] if failed else None,
                markers=dict(zip(ages.tolist(), y.tolist())),
            )
        )
    return SurpyvalData.from_items(items)


@pytest.mark.parametrize(
    "seed, inspect", [(801, None), (802, 0.5)], ids=["exact", "inspected"]
)
def test_the_parameters_are_recovered(seed, inspect):
    # 400 items: each parameter within 4 standard errors
    model = WeibullJointAFT.fit(
        _simulate(400, seed, inspect=inspect), marker_reference=CENTRE
    )
    assert model.maximum == "not proven"
    truth = np.array([TRUTH[name] for name in model.parameter_names])
    off = (model.params - truth) / model.standard_errors()
    assert np.all(np.abs(off) < 4), dict(zip(model.parameter_names, off))


# -- the rest of the model ----------------------------------------------------


def test_it_says_bounds_and_saves():
    model = _model()
    assert model.survival == "AFT" and model.causes == ["bearing", "seal"]
    assert model.parameter_names[-3:] == [
        "seal: alpha",
        "seal: beta",
        "seal: marker_effect",
    ]
    text = repr(model)
    assert "accelerated" in text and "Failure modes" in text
    ages = np.array([230.0, 400.0])
    p = model.predict(**ITEM)
    for again in (
        surpyval.from_dict(json.loads(json.dumps(model.to_dict()))),
        pickle.loads(pickle.dumps(model)),
    ):
        np.testing.assert_array_equal(again.params, model.params)
        np.testing.assert_allclose(again.predict(**ITEM).sf(ages), p.sf(ages))
        for mode in model.causes:
            np.testing.assert_allclose(
                again.predict(**ITEM).cif(ages, mode), p.cif(ages, mode)
            )
    low, high = np.asarray(p.cb(300.0)).ravel()
    assert low < float(p.sf(300.0)) < high


def test_a_shared_effect_is_nested():
    data = _arrays(_data())
    shared = WeibullJointAFT.fit(
        **data, marker_reference=CENTRE, shared=["marker_effect"]
    )
    assert shared.k == _model().k - 1
    assert shared.log_likelihood <= _model().log_likelihood
    test = _model().likelihood_ratio_test(shared)
    assert test["df"] == 1


def test_the_two_stage_fit_takes_them():
    data = _arrays(_data())
    both = WeibullJointAFT.fit(**data, how="two-stage")
    got = dict(zip(both.parameter_names, both.params))
    for mode in both.causes:
        own = dict(data, c=[int(label != mode) for label in data["e"]], e=None)
        alone = WeibullJointAFT.fit(**own, how="two-stage")
        for name in ("alpha", "beta", "marker_effect"):
            want = alone.params[alone.parameter_names.index(name)]
            assert got[f"{mode}: {name}"] == pytest.approx(want, rel=1e-9)


def test_several_markers():
    data = _marker_data(120, seed=6)
    fitter = JointAFT(
        Weibull,
        {
            "vibration": surpyval.degradation.LinearPath,
            "temperature": surpyval.degradation.LinearPath,
        },
        varying={"vibration": ["a", "b"], "temperature": ["a"]},
        random_effects="by_marker",
    )
    model = fitter.fit(
        **data,
        marker_reference=dict(zip(("vibration", "temperature"), CENTRES)),
    )
    assert model.maximum == "not proven"
    got = dict(zip(model.parameter_names, model.params))
    # the bearing follows the vibration, the seal the temperature
    assert got["bearing: vibration.marker_effect"] > 0
    assert got["seal: temperature.marker_effect"] > 0


def test_a_mode_whose_shape_runs_to_0_is_named():
    # Mode "a" fails an item when its marker reaches a level, whatever its
    # age: the limit of a shape of 0. The fit said that it was unverified,
    # and not which mode it was
    rng = np.random.default_rng(1)
    n = 40
    level = rng.normal(1.0, 0.3, n)
    rate = np.maximum(rng.normal(0.6, 0.15, n), 0.1)
    reached = 3.0 + 0.15 * np.log(rng.exponential(size=n))
    a = np.maximum((reached - level) / rate, 0.05)
    b = 4.0 * rng.weibull(2, n)
    x = np.minimum(np.minimum(a, b), 5.0)
    e = [
        "a" if t == u else "b" if t == v else None for t, u, v in zip(x, a, b)
    ]
    markers = [
        {
            round(float(s), 3): float(
                level[i] + rate[i] * s + rng.normal(0, 0.1)
            )
            for s in np.arange(0, x[i], 0.4)
        }
        for i in range(n)
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = WeibullJointAFT.fit(
            x=x, c=[int(k is None) for k in e], e=e, markers=markers
        )
    assert model.maximum == "unverified"
    beta = dict(zip(model.parameter_names, model.params))
    assert beta["a: beta"] < 0.05 < beta["b: beta"]
    said = [str(w.message) for w in caught]
    assert len(said) == 2, said
    assert "shape beta next to 0 for failure mode(s) 'a' (" in said[1]
    assert "'b'" not in said[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alone = WeibullJointAFT.fit(
            x=x, c=[int(k != "a") for k in e], markers=markers
        )
    assert alone.maximum == "no finite maximum"


def test_the_running_sum_of_the_ages_used_up_loses_none():
    # The age used up to each age of an interval is one: the earliest are
    # nothing beside the later ones, but not in logs
    parts = np.log(np.random.default_rng(0).exponential(size=(2, 37, 3)))
    parts[:, :4] -= 2000.0
    np.testing.assert_allclose(
        _running(parts), np.logaddexp.accumulate(parts, axis=1), 1e-13
    )
