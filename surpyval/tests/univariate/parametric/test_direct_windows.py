"""The Normal and the LogNormal on failures in windows, without a search
(``fitters.direct_windows``, docs/proofs/normal_direct_any)."""

import warnings

import numpy as np
import pytest
from scipy.integrate import quad

import surpyval as sp
from surpyval.univariate.parametric.fitters import direct_shape
from surpyval.univariate.parametric.fitters import direct_windows as direct
from surpyval.univariate.parametric.fitters import mle as mle_module
from surpyval.utils.newton_down import half_of

INF = np.inf
LAWS = [sp.Normal, sp.LogNormal]
#: The shares of the units with a window that starts, and one that ends
WINDOWS = {"late": (0.7, 0.0), "failed by": (0.0, 0.8), "both": (0.6, 0.6)}


def sample(seed, which, law=sp.Normal, units=30):
    rng = np.random.default_rng([seed, 29])
    z = rng.normal(size=units)
    x = np.exp(1 + 0.5 * z) if law is sp.LogNormal else 5 + 2 * z
    first, last = WINDOWS[which]
    late, by = rng.random(units) < first, rng.random(units) < last
    tl = np.where(late, x - np.abs(x) * rng.uniform(0.1, 0.6, units), -INF)
    tr = np.where(by, x + np.abs(x) * rng.uniform(0.3, 1.5, units), INF)
    return {"x": x, "tl": tl, "tr": tr, "n": rng.integers(1, 5, units)}


def searched(monkeypatch, law, data):
    with monkeypatch.context() as patch:
        patch.setattr(mle_module, "_without_a_search", lambda model: None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return law.fit(**data)


def units_of(seed, which):
    data = sample(seed, which)
    x = data["x"]
    return direct._windows(
        x, data["n"].astype(float), x - data["tl"], data["tr"] - x
    )


@pytest.mark.parametrize("law", LAWS, ids=["Normal", "LogNormal"])
@pytest.mark.parametrize("which", WINDOWS)
def test_it_is_what_the_search_ends_at(law, which, monkeypatch):
    for seed in range(4):
        data = sample(seed, which, law)
        found, before = law.fit(**data), searched(monkeypatch, law, data)
        assert found.optimizer == "direct" and before.optimizer != "direct"
        assert found.maximum == before.maximum == "verified"
        assert found.maximum_gap < 1e-11
        size = abs(before.neg_ll())
        assert found.neg_ll() <= before.neg_ll() + 1e-9 * size
        np.testing.assert_allclose(found.params, before.params, rtol=1e-3)
        np.testing.assert_allclose(
            found.standard_errors(), before.standard_errors(), rtol=1e-3
        )


@pytest.mark.parametrize("which", WINDOWS)
def test_weights_that_differ_are_searched_for(which):
    data = sample(5, which)
    data["w"] = np.random.default_rng(6).uniform(0.2, 3.0, len(data["x"]))
    assert sp.Normal.fit(**data).optimizer != "direct"
    data["w"] = np.full(len(data["x"]), 2.0)
    assert sp.Normal.fit(**data).optimizer == "direct"


@pytest.mark.parametrize("which", WINDOWS)
def test_the_unit_of_time_says_nothing(which):
    data = sample(7, which, sp.LogNormal)
    one = sp.LogNormal.fit(**data)
    normal = sp.Normal.fit(**data)
    for unit in (1e-6, 1e6):
        there = {**data, **{k: data[k] * unit for k in ("x", "tl", "tr")}}
        model = sp.LogNormal.fit(**there)
        assert model.optimizer == "direct"
        np.testing.assert_allclose(
            model.params, one.params + [np.log(unit), 0], rtol=1e-9
        )
        model = sp.Normal.fit(**there)
        assert model.optimizer == "direct"
        np.testing.assert_allclose(
            model.params, unit * normal.params, rtol=1e-9
        )


def moments(near, width):
    """Of the distance from the near end, by quadrature."""
    # (what is beyond is less than exp(-60) of it)
    reach = min(width, 120.0 / (near + np.sqrt(near * near + 1)))

    def of(f):
        return quad(
            lambda s: f(s * reach)
            * np.exp(-s * reach * (near + 0.5 * s * reach)),
            0,
            1,
            epsabs=0,
            epsrel=1e-13,
            limit=400,
        )[0]

    size = of(lambda t: 1.0)
    m, m2 = of(lambda t: t) / size, of(lambda t: t * t) / size
    v = of(lambda t: (t - m) ** 2) / size
    w = of(lambda t: (t - m) * (t * t - m2)) / size
    q = of(lambda t: (t * t - m2) ** 2) / size
    return np.log(reach * size), m, m2, v, w, q


@pytest.mark.parametrize("near", [0.0, 1.0, 30.0, 1000.0])
@pytest.mark.parametrize("width", [1e-9, 0.01, 2.0, INF])
def test_the_moments_from_the_near_end(near, width):
    want = np.array(moments(near, width))
    first, second = np.array([[near, -near - width], [near + width, -near]])
    cut = direct._cut(first, second, np.array([width, width]))
    got = np.array([cut.log_size, cut.mean, cut.mean_2, cut.v, cut.w, cut.q])
    # (the second range is the first one turned round)
    turned = np.array([1, -1, 1, 1, -1, 1])
    np.testing.assert_allclose(got[:, 0], want, rtol=1e-9)
    if near > 0:
        np.testing.assert_allclose(got[:, 1], turned * want, rtol=1e-9)


@pytest.mark.parametrize(
    "ends", [(-1.0, 3.5), (-6.0, 0.5), (-2.0, INF), (-INF, INF), (-1.0, 2.9)]
)
def test_the_moments_round_the_middle(ends):
    a, b = ends
    cut = direct._cut(*np.array([[a], [b], [b - a]]))
    low, high = max(a, -40.0), min(b, 40.0)

    def of(f):
        return quad(
            lambda z: f(z - cut.at[0]) * np.exp(-0.5 * z * z),
            low,
            high,
            epsabs=0,
            epsrel=1e-13,
            limit=400,
            points=[0],
        )[0]

    size = of(lambda t: 1.0)
    m, m2 = of(lambda t: t) / size, of(lambda t: t * t) / size
    log_size = np.log(size) + 0.5 * cut.at[0] ** 2
    want = [
        log_size,
        m,
        m2,
        of(lambda t: (t - m) ** 2) / size,
        of(lambda t: (t - m) * (t * t - m2)) / size,
        of(lambda t: (t * t - m2) ** 2) / size,
    ]
    got = [cut.log_size, cut.mean, cut.mean_2, cut.v, cut.w, cut.q]
    np.testing.assert_allclose(np.ravel(got), want, rtol=1e-9, atol=1e-13)


@pytest.mark.parametrize("which", WINDOWS)
def test_the_slopes(which):
    units, at = units_of(1, which), np.array([0.3, 1.4])
    seen = direct._look(units, at)
    for i, d in enumerate(np.eye(2) * 1e-5):
        up, down = direct._look(units, at + d), direct._look(units, at - d)
        assert (up.value - down.value) / 2e-5 == pytest.approx(
            seen.slope[i], rel=1e-7, abs=1e-6
        )
        np.testing.assert_allclose(
            (up.slope - down.slope) / 2e-5, seen.H[i], rtol=1e-6, atol=1e-6
        )


@pytest.mark.parametrize("which", WINDOWS)
def test_the_gap_holds(which):
    """Theorem 1 from places that are not the best."""
    units, tried = units_of(2, which), 0
    data = sample(2, which)
    x = data["x"]
    best = direct.best_in_windows(
        x, data["n"].astype(float), x - data["tl"], data["tr"] - x
    )
    mu, sigma = best.params
    top = np.array([1.0, mu]) / sigma**2
    least = direct._look(units, top).value
    for e in 10.0 ** np.arange(-7, -2):
        for turn in ([1, 1], [1, -1], [-1, 0], [0, 1]):
            at = top * (1 + e * np.array(turn))
            seen = direct._look(units, at)
            gap = direct._short_by(
                units, seen, at, seen.slope, half_of(seen.H)
            )
            if gap is not None:
                tried += 1
                assert seen.value - least <= gap * (1 + 1e-6) + 1e-11
    assert tried >= 4


def test_nothing_is_said_far_from_the_best():
    units, at = units_of(2, "both"), np.array([5.0, 0.0])
    seen = direct._look(units, at)
    half = half_of(seen.H)
    assert direct._short_by(units, seen, at, seen.slope, half) is None


def test_the_climb_from_a_lower_end():
    """Failures close to even in their windows: the best spread is many times
    that of the ages, and the first step would bring 1 / sigma^2 below 0."""
    y = np.linspace(0.02, 0.97, 25)
    asked = []
    lower_end = direct._lower_end

    def keep(*given):
        asked.append(lower_end(*given))
        return asked[-1]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(direct, "_lower_end", keep)
        for seed in range(40):
            y = np.sort(np.random.default_rng([seed, 3]).random(25))
            direct.best_in_windows(y, np.ones(25), y, 1 - y)
    assert sum(on is not None for on in asked) > 3


def test_no_best_answer():
    """Two heaps at the ends of the window: the even law and beyond."""
    x = np.array([0.01, 0.02, 0.5, 0.98, 0.99])
    assert direct.best_in_windows(x, np.ones(5), x, 1 - x) is None
    with pytest.warns(UserWarning):
        model = sp.Normal.fit(x, tl=0, tr=1)
    assert model.maximum != "verified" and model.optimizer != "direct"


def test_no_time_is_lost_without_a_best_answer(monkeypatch):
    """One look far down says that there is no lower end."""
    looks = []
    look = direct._look
    monkeypatch.setattr(
        direct, "_look", lambda *given: looks.append(1) or look(*given)
    )
    x = np.random.default_rng(1).beta(0.8, 0.8, 1000)
    assert direct.best_in_windows(x, np.ones(1000), x, 1 - x) is None
    assert len(looks) < 40


def test_a_window_from_0_says_nothing_of_a_lognormal():
    x = [1.0, 2.0, 3.0, 5.0]
    plain, zero = sp.LogNormal.fit(x), sp.LogNormal.fit(x, tl=0)
    np.testing.assert_allclose(zero.params, plain.params, rtol=1e-6)
    of_data = sp.SurpyvalData(x, tl=0, tr=9)
    since = sp.SurpyvalData(x, tr=9)
    np.testing.assert_array_equal(
        direct_shape.solve(sp.LogNormal, of_data).params,
        direct_shape.solve(sp.LogNormal, since).params,
    )


def test_zeros_beside_late_entries(monkeypatch):
    data = {"x": [0, 0, 2, 3, 4, 5, 7], "tl": [-INF] * 4 + [1.0] * 3}
    model = sp.LogNormal.fit(**data, zi=True)
    before = searched(monkeypatch, sp.LogNormal, {**data, "zi": True})
    assert model.neg_ll() <= before.neg_ll() + 1e-9
    assert model.maximum == before.maximum == "verified"
    assert model.optimizer == "direct" and model.f0 == 0.5
    # with a window that ends the share does not split off
    data["tr"] = [9.0] * 7
    model = sp.LogNormal.fit(**data, zi=True)
    before = searched(monkeypatch, sp.LogNormal, {**data, "zi": True})
    assert model.optimizer != "direct"
    np.testing.assert_allclose(model.params, before.params)


def test_the_theorem_is_named():
    from surpyval.univariate.parametric._existence import theorem_of_fit

    model = sp.Normal.fit([4, 7, 9, 12, 15], tl=3)
    assert model.optimizer == "direct"
    assert theorem_of_fit(model) == "proofs/normal_direct_any: Theorem 1"
    assert model.maximum_check().status == "proven"


def running(seed, law, units=30):
    """Failures and units still running, some of both watched late."""
    data = sample(seed, "late", law, units)
    del data["tr"]
    rng = np.random.default_rng([seed, 31])
    x, tl = data["x"], data["tl"]
    stop = np.quantile(x, 0.7) * rng.uniform(0.8, 1.2, units)
    c = ((stop < x) & (stop > tl)).astype(int)
    return {**data, "x": np.where(c == 1, stop, x), "c": c}


@pytest.mark.parametrize("law", LAWS, ids=["Normal", "LogNormal"])
def test_running_units_beside_late_entries(law, monkeypatch):
    for seed in range(6):
        data = running(seed, law)
        found, before = law.fit(**data), searched(monkeypatch, law, data)
        assert found.optimizer == "direct" and before.optimizer != "direct"
        assert found.maximum == before.maximum == "verified"
        assert found.maximum_gap < 1e-10
        size = abs(before.neg_ll())
        assert found.neg_ll() <= before.neg_ll() + 1e-9 * size
        np.testing.assert_allclose(found.params, before.params, rtol=1e-3)
        np.testing.assert_allclose(
            found.standard_errors(), before.standard_errors(), rtol=1e-3
        )
        assert found.maximum_check().status == "proven"


@pytest.mark.parametrize("law", LAWS, ids=["Normal", "LogNormal"])
@pytest.mark.parametrize("unit", [1e-6, 1e6])
def test_the_unit_of_time_with_running_units(law, unit):
    data = running(3, law)
    one = law.fit(**data)
    there = {**data, "x": data["x"] * unit, "tl": data["tl"] * unit}
    model = law.fit(**there)
    assert model.optimizer == "direct"
    want = unit * one.params
    if law is sp.LogNormal:
        want = one.params + [np.log(unit), 0]
    np.testing.assert_allclose(model.params, want, rtol=1e-9)


@pytest.mark.parametrize(
    "law, tl", [(sp.LogNormal, 1e-300), (sp.Normal, -1e300)]
)
def test_a_window_that_cuts_nothing_off(law, tl):
    data = running(4, law)
    del data["tl"]
    plain, cut = law.fit(**data), law.fit(**data, tl=tl)
    assert plain.optimizer == cut.optimizer == "direct"
    assert cut.maximum == "verified"
    np.testing.assert_allclose(cut.params, plain.params, rtol=1e-12)
    # (the likelihood without the failures' own count is that of the window)
    assert cut.neg_ll() == pytest.approx(plain.neg_ll(), rel=1e-12)


def test_running_units_and_no_best_answer():
    data = {"x": [2.1, 9, 9, 9], "c": [0, 1, 1, 1], "tl": [2] * 4}
    data = sp.SurpyvalData(**data)
    assert direct_shape.solve(sp.LogNormal, data) is None


def test_what_beside_a_window_is_searched_for():
    one = {"x": [2, 3, 4, 5, 6], "tl": 1}
    for more in (
        {"c": [0, 0, 0, -1, 1]},
        {"c": [0, 0, 0, 1, 1], "tr": 20},
        {"c": [0, 0, 0, 1, 1], "w": [1, 2, 1, 1, 1]},
    ):
        data = sp.SurpyvalData(**one, **more)
        assert direct_shape.solve(sp.Normal, data) is None


@pytest.mark.parametrize(
    "y, before, after",
    [
        ([1.0, INF], [1.0, 1.0], [1.0, 1.0]),
        ([1.0, 2.0], [-1.0, 1.0], [1.0, 1.0]),
        ([1.0, 2.0], [0.0, 1.0], [0.0, 1.0]),
        ([2.0, 2.0], [1.0, 1.0], [1.0, 1.0]),
    ],
)
def test_what_is_no_question(y, before, after):
    given = map(np.array, (y, [1.0, 1.0], before, after))
    assert direct.best_in_windows(*given) is None
