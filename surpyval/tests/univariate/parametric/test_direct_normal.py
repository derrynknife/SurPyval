"""The Normal and the LogNormal without a search (``fitters.direct_normal``,
docs/proofs/normal_direct)."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric.fitters import direct_normal as direct
from surpyval.univariate.parametric.fitters import direct_shape
from surpyval.univariate.parametric.fitters import mle as mle_module
from surpyval.utils.newton_down import half_of
from surpyval.utils.theorems import is_read

INF = np.inf
LAWS = [sp.Normal, sp.LogNormal]
#: The shares of failures at known ages, running units, units found failed
#: and ranges
ROWS = {
    "running": [0.6, 0.4, 0, 0],
    "mixed": [0.3, 0.3, 0.2, 0.2],
    "looks": [0, 0.3, 0.3, 0.4],
    "status": [0, 0.5, 0.5, 0],
}


def sample(seed, rows, law=sp.Normal, units=40):
    rng = np.random.default_rng([seed, 17])
    z = rng.normal(size=units)
    x = np.exp(1 + 0.5 * z) if law is sp.LogNormal else 5 + 2 * z
    c = rng.choice([0, 1, -1, 2], units, p=ROWS[rows])
    if rows == "status":
        # (each looked at once: it had failed by then, or was running)
        at = rng.permutation(x)
        x, c = at, np.where(x <= at, -1, 1)
    long = rng.choice([1e-3, 0.5, 4.0], units)
    data = [[a, a + w] if k == 2 else a for a, w, k in zip(x, long, c)]
    return {"x": data, "c": c.tolist(), "n": rng.integers(1, 5, units)}


def searched(monkeypatch, law, data):
    with monkeypatch.context() as patch:
        patch.setattr(mle_module, "_without_a_search", lambda model: None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return law.fit(**data)


def pieces(seed, rows):
    """The units as they are looked at, and the best place."""
    data = sample(seed, rows)
    kept = {}
    look = direct._look

    def keep(units, at):
        kept.update(units=units, at=at)
        return look(units, at)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(direct, "_look", keep)
        found = direct_shape.solve(sp.Normal, sp.SurpyvalData(**data))
    assert found is not None
    return kept["units"], kept["at"]


@pytest.mark.parametrize("law", LAWS, ids=["Normal", "LogNormal"])
@pytest.mark.parametrize("rows", ROWS)
def test_it_is_what_the_search_ends_at(law, rows, monkeypatch):
    for seed in range(4):
        data = sample(seed, rows, law)
        found, before = law.fit(**data), searched(monkeypatch, law, data)
        assert found.optimizer == "direct" and before.optimizer != "direct"
        assert found.maximum == "verified" and found.maximum_gap < 1e-11
        assert found.maximum_check().status == "proven"
        assert found.neg_ll() <= before.neg_ll() + 1e-10
        spread = before.standard_errors()
        assert np.all(np.abs(found.params - before.params) < 1e-3 * spread)
        np.testing.assert_allclose(found.standard_errors(), spread, rtol=1e-3)


def exactly(first, long):
    """What ``_between`` gives, in many digits."""
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 80
    a = mp.mpf(float(first))
    b = a + mp.mpf(float(long))
    low, high = (a, b) if a + b > 0 else (-b, -a)
    chance = (mp.erfc(low / mp.sqrt(2)) - mp.erfc(high / mp.sqrt(2))) / 2
    p_1, p_2 = mp.npdf(a) / chance, mp.npdf(b) / chance
    return -mp.log(chance), p_1, p_2, p_1 - p_2 - a, b - p_1 + p_2


def test_a_range_of_the_law_keeps_its_digits():
    rng = np.random.default_rng(1)
    first = rng.choice([-1, 1], 400) * 10 ** rng.uniform(-3, 2.5, 400)
    long = 10 ** rng.uniform(-9, 2, 400)
    first[::3] = -long[::3] * rng.uniform(0, 1, len(first[::3]))
    with np.errstate(all="ignore"):
        found = direct._between(first, long)
    for i, (a, d) in enumerate(zip(first, long)):
        for ours, exact in zip(found, exactly(a, d)):
            if abs(exact) > 1e-280:
                size = max(1.0, abs(exact)) if ours is found[0] else exact
                assert abs(ours[i] - exact) <= 1e-12 * abs(size), (a, d)


def test_the_mean_below_a_cut_keeps_its_digits():
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 60
    v = np.concatenate([-np.geomspace(1e-2, 1e8, 80), np.linspace(0, 35, 40)])
    h, m = direct._below(v)
    for at, one, two in zip(v, h, m):
        z = mp.mpf(float(at))
        exact = mp.npdf(z) / (mp.erfc(-z / mp.sqrt(2)) / 2)
        assert abs(one - exact) <= 1e-12 * exact
        assert abs(two - (z + exact)) <= 1e-12 * (z + exact)


@pytest.mark.parametrize("rows", ROWS)
def test_the_slopes_are_those_of_the_value(rows):
    units, best = pieces(1, rows)
    at = best + 0.1
    look = direct._look(units, at)
    slope, H = direct._slope(units, look, at), direct._matrix(units, look, at)
    step = 1e-5
    for j, along in enumerate(np.eye(2) * step):
        up, down = at + along, at - along
        above, below = direct._look(units, up), direct._look(units, down)
        rise = (above.value - below.value) / (2 * step)
        assert rise == pytest.approx(slope[j], rel=1e-6, abs=1e-5)
        bend = direct._slope(units, above, up)
        bend = (bend - direct._slope(units, below, down)) / (2 * step)
        np.testing.assert_allclose(bend, H[j], rtol=1e-6, atol=1e-4)


@pytest.mark.parametrize("rows", ROWS)
def test_one_look_says_how_far_off_the_best_is(rows):
    """Theorem 3 and Corollary 1, from places near and far."""
    rng = np.random.default_rng(5)
    said = 0
    for seed in range(3):
        units, best = pieces(seed, rows)
        value = direct._look(units, best).value
        for size in (1e-4, 1e-3, 1e-2, 0.05, 0.2):
            for _ in range(20):
                at = best + size * rng.normal(size=2)
                if at[0] <= 0:
                    continue
                look = direct._look(units, at)
                slope = direct._slope(units, look, at)
                half = half_of(direct._matrix(units, look, at))
                gap = direct._short_by(units, look, at, slope, half)
                if gap is None:
                    continue
                said += 1
                assert look.value - value <= gap * (1 + 1e-9) + 1e-11
                if size < 1e-3:
                    # (and is no more than it has to be)
                    assert gap <= 1.2 * (look.value - value) + 1e-11
    assert said > 40


def test_the_weight_of_a_unit_with_one_end():
    """Lemma 1: the log of ``psi''`` falls, no faster than ``m``."""
    v = np.linspace(-12, 12, 4001)
    h, m = direct._below(v)
    rate = np.gradient(np.log(h * m), v)[1:-1]
    assert np.all(rate <= 1e-5) and np.all(rate >= -m[1:-1] - 1e-5)
    assert np.all((h * m < 1) & (h * m > 0))
    rise = np.gradient(m, v)[1:-1]
    assert np.all((rise > 0) & (rise < 1 + 1e-6))


def test_the_weights_of_a_unit_between_two_ages():
    """Lemma 3: in a move of at most ``log 2 / 12 M`` each log falls by at
    most ``5 M t``."""
    rng = np.random.default_rng(9)
    for _ in range(500):
        first, long = rng.normal() * 3, 10 ** rng.uniform(-3, 1.5)
        by_1, by_2 = rng.normal(size=2)
        apart = by_2 - by_1
        with np.errstate(all="ignore"):
            _, p, q, d, e, _ = (
                float(v[0])
                for v in direct._between(np.array([first]), np.array([long]))
            )
        if p * q == 0:
            continue
        most = max(
            d * abs(by_1),
            e * abs(by_2),
            p * abs(apart),
            q * abs(apart),
            q * e / d * abs(apart),
            p * d / e * abs(apart),
        )
        t = np.linspace(0, np.log(2) / (12 * most), 20)[1:]
        with np.errstate(all="ignore"):
            after = direct._between(first + t * by_1, long + t * apart)
        weights = (
            (after.p_1 * after.e_1, p * d),
            (after.p_2 * after.e_2, q * e),
            (after.p_1 * after.p_2, p * q),
        )
        for there, here in weights:
            assert np.all(np.log(there / here) >= -5 * most * t - 1e-9)


@pytest.mark.parametrize(
    "law, data",
    [
        # one failure among a million running, and far tails
        (sp.LogNormal, {"x": [5, 6, 10], "c": [0, 1, 1], "n": [1, 5e5, 5e5]}),
        (sp.Normal, {"x": [1, 2, 4, -1e4], "c": [0, 0, 0, 1]}),
        (sp.Normal, {"x": [1, 2, 4, -1e4], "c": [0, 0, 0, -1]}),
        (sp.Normal, {"x": [1, 2, 4, [500, 501]], "c": [0, 0, 0, 2]}),
        (sp.Normal, {"x": [1, 2, 4, [3, 1e9]], "c": [0, 0, 0, 2]}),
        # ages of any size
        (sp.LogNormal, {"x": [1e-300, 3e-300, 1e300], "c": [0, 0, 1]}),
        (sp.LogNormal, {"x": [5e-324, 1e-310, 1.0], "c": [0, 0, 1]}),
        # nothing known but by looks
        (sp.Normal, {"x": [[1, 2], [2, 3], [3, 4]], "c": [2, 2, 2]}),
        (sp.LogNormal, {"x": [1, 2, 3, 4, 5, 6], "c": [1, -1] * 3}),
        # at the age 0
        (sp.LogNormal, {"x": [0, 2, 3, 4, 5], "c": [1, 0, 0, 0, 1]}),
        (sp.LogNormal, {"x": [[0, 2], 3, 4, 5], "c": [2, 0, 0, 1]}),
    ],
)
def test_data_far_out(law, data, monkeypatch):
    data = {**data, "n": np.array(data.get("n", [1] * len(data["x"])), int)}
    found = law.fit(**data)
    before = searched(monkeypatch, law, data)
    assert found.optimizer == "direct" and found.maximum == "verified"
    assert found.neg_ll() <= before.neg_ll() + 1e-9 * abs(before.neg_ll())


def test_ages_that_agree_to_twelve_digits():
    z = np.array([-13.0, -6, -2, 0, 1, 5, 9, 14])
    c = [0, 0, 1, 0, 0, 1, 0, 1]
    # (whole steps of the last digits, so that the differences are exact)
    unit = 2.0**-20
    near = sp.Normal.fit(1e6 + unit * z, c=c)
    plain = sp.Normal.fit(z, c=c)
    assert near.optimizer == "direct" and near.maximum == "verified"
    assert near.params[1] / unit == pytest.approx(plain.params[1], rel=1e-9)


def test_a_far_range_beside_ages_that_are_close():
    """Corollary 1: the second end of a range is none where nothing of the law
    is there."""
    x = [[1e5, 1.1e5], 1e5, 1e5 + 0.002, 1e5 - 0.001, 1e5 + 0.001]
    model = sp.Normal.fit(x, c=[2, 0, 0, -1, 1])
    assert model.optimizer == "direct" and model.maximum == "verified"
    plain = sp.Normal.fit([1e5, *x[1:]], c=[1, 0, 0, -1, 1])
    np.testing.assert_allclose(model.params, plain.params, rtol=1e-9)


@pytest.mark.parametrize("law", LAWS, ids=["Normal", "LogNormal"])
def test_other_fits_are_searched_for_or_have_a_formula(law):
    x, c = [2, 3, 4, 5, 7], [0, 0, 1, 0, 1]
    assert law.fit(x).optimizer == "closed-form"
    assert law.fit(x, c=c).optimizer == "direct"
    with direct_shape.by_a_search():
        assert law.fit(x, c=c).optimizer != "direct"
    # (late entries beside running units are solved, one found failed is not)
    assert law.fit(x, c=c, tl=1).optimizer == "direct"
    assert law.fit(x, c=[0, 0, -1, 0, 1], tl=1).optimizer != "direct"
    assert law.fit(x, c=c, fixed={"sigma": 1.0}).optimizer != "direct"


def test_the_start_of_another_fit_is_searched_for(monkeypatch):
    """With windows, a share or a held parameter the start is the one that it
    was: its last digits can decide where a search on data without a maximum
    stops."""
    asked = []
    solve = mle_module.solve

    def spy(dist, data):
        found = solve(dist, data)
        asked.append(found is not None)
        return found

    monkeypatch.setattr(mle_module, "solve", spy)
    x, c = [2, 3, 4, 5, 7, 8], [0, 0, 1, 0, 1, 0]
    options = (
        {"c": [0, 0, -1, 0, 1, 0], "tl": 1},
        {"c": c, "lfp": True},
        {"c": c, "fixed": {"sigma": 0.5}},
    )
    for option in options:
        sp.LogNormal.fit(x, **option)
        assert not any(asked)
    # A plain fit is solved without a start, and the start, once it is asked
    # for, is the direct Normal fit of the logs
    asked.clear()
    model = sp.LogNormal.fit(x, c=c)
    assert asked == [True]
    assert np.all(np.isfinite(model.fitting_info["init"]))
    assert asked == [True, True]


def test_zeros_are_split_off(monkeypatch):
    x, c = [0, 0, 3, 4, 5, 7, 9], [0, 0, 0, 0, 0, 0, 1]
    model = sp.LogNormal.fit(x, c=c, zi=True)
    assert model.optimizer == "direct" and model.f0 == pytest.approx(2 / 7)
    alone = sp.LogNormal.fit(x[2:], c=c[2:])
    np.testing.assert_allclose(model.params, alone.params, rtol=1e-12)
    # not where a unit found failed can have failed at 0
    c[-2] = -1
    assert sp.LogNormal.fit(x, c=c, zi=True).optimizer != "direct"


@pytest.mark.parametrize("law", LAWS, ids=["Normal", "LogNormal"])
def test_it_names_the_theorem_that_it_rests_on(law):
    answer = law.fit([2, 3, 4, 5, 7], c=[0, 0, 1, 0, 1]).maximum_check()
    assert answer.status == "proven" and answer.maximum_exists
    assert answer.theorem == "proofs/normal_direct: Theorem 3"
    # (called proven once somebody has read it)
    read = is_read(answer.theorem)
    assert ("written, not read yet" in repr(answer)) is not read


def test_with_zeros_split_off_it_names_two():
    x, c = [0, 0, 3, 4, 5, 7, 9], [0, 0, 0, 0, 0, 0, 1]
    answer = sp.LogNormal.fit(x, c=c, zi=True).maximum_check()
    names = "proofs/normal_direct: Theorem 3; "
    names += "proofs/weibull_direct_late: Theorem 7"
    assert answer.theorem == names


def test_a_saved_model_and_what_is_asked_of_it():
    data = sample(3, "running", sp.LogNormal)
    model = sp.LogNormal.fit(**data)
    again = sp.from_dict(model.to_dict())
    assert again.maximum == "verified"
    assert again.maximum_gap == model.maximum_gap
    np.testing.assert_array_equal(again.params, model.params)
    for method in ("wald", "lr"):
        low, high = np.ravel(model.param_cb("mu", method=method))
        assert low < model.params[0] < high


def test_units_without_a_spread_have_no_answer():
    one = np.array([1.0, 1.0])
    assert direct.best_normal(one, np.array([0, 1]), one) is None
    assert direct.best_normal(one, np.array([0, 0]), 0 * one) is None
    assert direct.best_normal(one * INF, np.array([0, 1]), one) is None
    long = np.array([0.0, INF])
    assert direct.best_normal(one, np.array([0, 2]), one, long) is None


def test_weights_that_differ_are_not_passed_over(monkeypatch):
    """The best answer without the weights can have the same likelihood with
    them: that of two failures alike far from their middle. It was taken for
    the best."""
    data = {"x": [1.4, 5.5, 5.9], "c": [1, 0, 0], "w": [2.0, 1.0, 3.0]}
    model = sp.Normal.fit(**data)
    assert model.maximum == "verified" and model.optimizer != "direct"
    # (all but the closed form of the two failures: the third says nothing)
    np.testing.assert_allclose(model.params, [5.8, 0.03**0.5], rtol=1e-6)
    zeros = {"x": [0, 5.5, 5.9, 1.4], "c": [0, 0, 0, 1]}
    zeros["w"] = [1.0, 1.0, 3.0, 2.0]
    model = sp.LogNormal.fit(**zeros, zi=True)
    assert model.optimizer != "direct"
    # weights that are all the same say nothing
    data["w"] = [2.0, 2.0, 2.0]
    model = sp.Normal.fit(**data)
    assert model.optimizer == "direct"
    np.testing.assert_allclose(model.params, [5.7, 0.2], rtol=1e-6)
