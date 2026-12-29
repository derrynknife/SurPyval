"""The Gamma without a search (``fitters.direct_gamma``,
docs/proofs/gamma_direct)."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests._helpers import a_law_of_ones_own
from surpyval.univariate.parametric.fitters import direct_gamma as direct
from surpyval.univariate.parametric.fitters import direct_shape
from surpyval.univariate.parametric.fitters import mle as mle_module
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.theorems import is_read

INF = np.inf


def sample(seed, running=True, unit=1.0):
    """Units of a Gamma with a shape from 0.05 to 300, some of them watched
    up to one age, or each up to its own."""
    rng = np.random.default_rng([seed, 2496])
    units = int(rng.choice([5, 12, 40, 150]))
    k = 10 ** rng.uniform(-1.3, 2.5)
    x = rng.gamma(k, 1 / k, units) * unit
    c = np.zeros(units, dtype=int)
    if running:
        end = np.quantile(x, rng.uniform(0.3, 0.9))
        if seed % 2:
            end = 2 * end * rng.uniform(size=units)
        c = (x > end).astype(int)
        x = np.minimum(x, end)
    return {"x": x, "c": c, "n": rng.integers(1, 5, units)}


def searched(monkeypatch, data, law=sp.Gamma):
    with monkeypatch.context() as patch:
        patch.setattr(mle_module, "_without_a_search", lambda model: None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return law.fit(**data)


def units_of(data):
    failed = np.asarray(data["c"]) == 0
    n = np.asarray(data["n"], dtype=float)
    return direct._units_of(np.asarray(data["x"], dtype=float), failed, n)[0]


def has_one(data):
    """Whether no one age explains every row."""
    x, failed = np.asarray(data["x"]), np.asarray(data["c"]) == 0
    if not failed.any():
        return False
    first, last = np.min(x[failed]), np.max(x[failed])
    return first < last or np.max(x) > last


@pytest.mark.parametrize("running", [False, True])
@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
def test_it_is_what_the_search_ends_at(running, unit, monkeypatch):
    for seed in range(8):
        data = sample(seed, running, unit)
        if not has_one(data):
            continue
        found, before = sp.Gamma.fit(**data), searched(monkeypatch, data)
        assert found.optimizer == "direct" and before.optimizer != "direct"
        assert found.maximum == "verified" and found.maximum_gap < 1e-9
        assert found.maximum_check().status == "proven"
        size = max(1.0, abs(before.neg_ll()))
        assert found.neg_ll() <= before.neg_ll() + 1e-12 * size
        assert found.neg_ll() == pytest.approx(before.neg_ll(), rel=1e-7)
        spread = before.standard_errors()
        assert np.all(np.abs(found.params - before.params) < 1e-3 * spread)
        np.testing.assert_allclose(found.standard_errors(), spread, rtol=5e-3)


# The law cut off, beside many digits


def exactly(k, w):
    """What ``_cut_off`` gives, by sums over pieces."""
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 40
    k, w = mp.mpf(float(k)), mp.mpf(float(w))
    beta = k * (mp.log(k) - mp.psi(0, k))
    # (evenly spread in the age to where there is nothing left, e^-60)
    age = mp.exp(max(w, 0)) if w > 0 else mp.mpf(1)
    end = mp.log(age + 60 / k + 11 / mp.sqrt(k))
    ends = mp.linspace(w, end, 41)

    def mean(of):
        def weighed(v):
            P = k * (mp.expm1(v) - v)
            return mp.exp(-P) * of(beta - P, mp.expm1(v))

        return mp.quad(weighed, ends)

    size = mp.loggamma(k) + k - k * mp.log(k)
    chance = mean(lambda s, x: 1)
    s, x, ss, sx, xx = (
        mean(of) / chance
        for of in (
            lambda s, x: s,
            lambda s, x: x,
            lambda s, x: s * s,
            lambda s, x: s * x,
            lambda s, x: x * x,
        )
    )
    one = k**2 * mp.psi(1, k) - k
    bends = s + ss - one - s**2, x + sx - s * x, k * xx - 1 - x - k * x**2
    return mp.log(chance) - size, s, x, *bends


@pytest.mark.parametrize("k", [0.3, 1.0, 7.5, 40.0, 1e4, 1e8, 1e13])
def test_the_law_cut_off_keeps_its_digits(k):
    w = np.array([-4.0, -1.0, -0.2, 0.0, 0.7, 2.5, 5.0]) * min(1, k**-0.5)
    most = k * float(direct._fall(w[-1:])[0])
    found = direct._cut_off(k, w, most)
    root = k**-0.5
    for j, place in enumerate(w):
        exact = exactly(k, place)
        for ours, true, size in zip(found, exact, (1, 1, root, 1, root, 1)):
            assert abs(ours[j] - true) <= 1e-12 * max(abs(true), size)


@pytest.mark.parametrize("k", [1.6e-3, 0.05, 0.9, 30.0])
def test_a_place_that_nearly_all_is_beyond_keeps_its_digits(k):
    """By the series of the chance before it: 1 is not in the way of the
    digits of what is left of it."""
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 60
    w = np.array([-20.0, -6.0, -3.0, -1.0]) / (k if k < 1 else k**0.5)
    found = direct._cut_off(k, w, 0.0).log_chance
    for ours, place in zip(found, w):
        age = k * mp.exp(mp.mpf(float(place)))
        term = total = 1 / mp.mpf(k)
        for j in range(1, 300):
            term *= age / (mp.mpf(k) + j)
            total += term
        below = total * mp.exp(k * mp.log(age) - age - mp.loggamma(k))
        exact = mp.log(1 - below)
        assert abs(ours - exact) <= 1e-12 * abs(exact) + 1e-18


def test_the_functions_of_the_shape_keep_their_digits():
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 60
    for k in np.geomspace(1e-4, 1e14, 60):
        at = mp.mpf(float(k))
        beta = at * (mp.log(at) - mp.psi(0, at))
        spread = at**2 * mp.psi(1, at) - at
        size = mp.loggamma(at) + at - at * mp.log(at)
        assert abs(direct._beta(k) - beta) < 3e-14
        assert abs(direct._information(k) - spread) < 3e-14
        assert abs(direct._log_size(k) - size) < 1e-13 * max(1, abs(size))
        assert 0.5 < beta < 1 and 0.5 < spread < 1


# Every unit failed


@pytest.mark.parametrize(
    "s", [1e-26, 1e-12, 1e-3, 0.05, 0.6, 3.0, 40.0, 600.0]
)
def test_five_steps_are_enough(s):
    """Theorem 1: the steps never pass the root, and by how much they are off
    has a limit."""
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 90
    s = mp.mpf(s)

    def step(u):
        k = 1 / u
        over = mp.log(k) - mp.psi(0, k) - s
        return u - over / (k**2 * mp.psi(1, k) - k)

    root = 2 * s
    for _ in range(11):
        root = step(root)
    u = 2 * s
    for most in (1, 0.29, 0.025, 1.8e-4, 9e-9, 3e-17):
        assert -mp.mpf(10) ** -40 < u / root - 1 <= most
        u = step(u)
    k, over = direct._shape(float(s))
    assert abs(k * root - 1) < 1e-13 and over <= 1e-14 * float(s)


@pytest.mark.parametrize("k", [0.01, 1.0, 30.0, 1e5, 1e9])
def test_ages_of_any_shape(k):
    """The mean is that of the ages, and the slope in the shape is 0, in many
    digits."""
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 60
    x = np.random.default_rng(3).gamma(k, 1.0, 30)
    x = x[x > 0]
    model = sp.Gamma.fit(x)
    assert model.maximum == "verified"
    shape, rate = (mp.mpf(float(v)) for v in model.params)
    ages = [mp.mpf(float(v)) for v in x]
    mean = mp.fsum(ages) / len(ages)
    assert abs(shape / rate / mean - 1) < 1e-14
    s = mp.log(mean) - mp.fsum(mp.log(v) for v in ages) / len(ages)
    off = (mp.log(shape) - mp.psi(0, shape)) / s - 1
    assert abs(off) < 1e-6 if k > 1e8 else abs(off) < 1e-10


def test_the_gap_of_units_that_all_failed():
    """Theorem 1, from shapes above the root of ``1 / k``."""
    units = units_of(sample(4, running=False))
    k, _ = direct._shape(units.spread)
    best = direct._look(units, np.array([np.log(k), 0.0])).value
    for off in (1e-8, 1e-4, 0.01, 0.1, 0.4):
        u = (1 + off) / k
        over = u * direct._beta(1 / u) - units.spread
        gap = 2 * units.failed * over**2 / (u * (u - 2 * over))
        short = best - direct._look(units, np.array([-np.log(u), 0.0])).value
        assert -1e-11 <= short <= gap + 1e-11


# With units still running


@pytest.mark.parametrize("seed", range(6))
def test_the_slopes_are_those_of_the_value(seed):
    """Lemma 1."""
    units = units_of(sample(seed))
    at = direct._start(units) + np.array([0.2, -0.1])
    look, step = direct._look(units, at), 1e-5
    for j, along in enumerate(np.eye(2) * step):
        above, below = (direct._look(units, at + s * along) for s in (1, -1))
        rise = (above.value - below.value) / (2 * step)
        assert rise == pytest.approx(look.slope[j], rel=1e-5, abs=1e-4)
        bend = (below.slope - above.slope) / (2 * step)
        np.testing.assert_allclose(bend, look.H[j], rtol=1e-5, atol=1e-3)


@pytest.mark.parametrize("seed", [1, 2, 5, 6, 9])
def test_the_climb_arrives_from_any_start(seed):
    """Theorem 2."""
    data = sample(seed)
    units, model = units_of(data), sp.Gamma.fit(**data)
    best = np.log(model.params[0])
    rng = np.random.default_rng(seed)
    arrived = 0
    for _ in range(12):
        start = np.array([rng.uniform(-5, 9), rng.uniform(-3, 3)])
        with np.errstate(all="ignore"):
            if direct._look(units, start) is None:
                # (a unit still running has no chance that a double can hold)
                continue
            at, _, looks = direct._climb(units, start, 1e-10)
        assert at[0] == pytest.approx(best, abs=1e-7) and looks < 80
        arrived += 1
    assert arrived > 4


def test_one_look_says_how_far_off_the_best_is():
    """Theorem 3, from places near and far."""
    rng = np.random.default_rng(5)
    said = 0
    for seed in range(12):
        data = sample(seed)
        if not has_one(data):
            continue
        units = units_of(data)
        with np.errstate(all="ignore"):
            at, best, _ = direct._climb(units, direct._start(units), 1e-10)
        for size in (1e-9, 1e-7, 1e-5, 1e-3, 0.1):
            for _ in range(5):
                there = at + size * rng.normal(size=2)
                look = direct._look(units, there)
                gap = direct._short_by(units, there, look)
                if gap is not None:
                    said += 1
                    level = 1e-13 * max(1, abs(best.value), units.failed)
                    assert best.value - look.value <= gap + 20 * level
                assert gap is None or size < 0.01
    assert said > 60


def test_the_third_slope_of_a_unit_has_its_bound():
    """Lemma 2 and Corollary 1, for one unit still running: by differences of
    the second slope along lines."""
    rng = np.random.default_rng(8)
    for _ in range(60):
        k, place = 10 ** rng.uniform(-2, 6), rng.uniform(-3, 4)
        w = np.array([place * min(1.0, k**-0.5)])
        units = direct._Units(1e-300, 0.0, w, np.ones(1))
        one, q = direct._information(k), max(1.0, k**-0.5)
        angle = rng.uniform(0, 2 * np.pi)
        h = np.array([np.cos(angle) / one**0.5, np.sin(angle) / k**0.5])
        most = 1030 * q**3 * direct._of_the_running(k, w, np.ones(1))[0]
        bends = []
        for way in (0.0, 1 / (500 * q)):
            look = direct._look(units, np.array([np.log(k), 0.0]) + way * h)
            bends.append(h @ look.H @ h)
        assert abs(bends[1] - bends[0]) * 500 * q <= most


@pytest.mark.parametrize("k", [1e-4, 0.003, 0.1, 1.0, 1.7, 30.0, 1e4, 1e13])
@pytest.mark.parametrize("most", [0.0, 5.0, 500.0])
def test_how_far_off_the_sums_can_be(k, most):
    """Lemma 3: what is allowed for is next to nothing at every shape, and
    seen to be more where the net is coarse."""
    net = direct._net(k, most)
    assert 0.0 in net and k * direct._fall(net[:1])[0] >= 60.5
    assert k * direct._fall(net[-1:])[0] >= most + 60.5
    with np.errstate(over="ignore", invalid="ignore"):
        assert direct._off(k, net) < 1e-17
        assert not direct._off(k, net[::-6][::-1]) < 1e-12


@pytest.mark.parametrize("k", [0.01, 1.0, 40.0])
def test_the_sums_are_off_by_less_than_is_allowed(k):
    """Lemma 3 (i), on pieces far too long: against 40 digits."""
    mp = pytest.importorskip("mpmath")
    places, weights = np.polynomial.legendre.leggauss(12)
    with mp.workdps(40):
        x = [
            mp.findroot(lambda t: mp.legendre(12, t), mp.mpf(float(v)))
            for v in places
        ]
        weights = [
            2 / ((1 - t**2) * mp.diff(lambda v: mp.legendre(12, v), t) ** 2)
            for t in x
        ]
        shape = mp.mpf(k)

        def cube(w):
            P = shape * (mp.expm1(w) - w)
            return (1 + P) ** 3 * mp.exp((1 + P) / 100 - P)

        net = direct._net(k, 5.0)
        for low, high in ((0, 9), (len(net) // 2, len(net) // 2 + 6)):
            ends = net[[low, high]]
            if ends[0] < 0 < ends[1]:
                ends[0] = 0.0
            middle = (mp.mpf(float(ends[0])) + mp.mpf(float(ends[1]))) / 2
            half = mp.mpf(float(ends[1])) - middle
            parts = mp.linspace(middle - half, middle + half, 9)
            exact = mp.quad(cube, parts)
            found = half * mp.fsum(
                v * cube(middle + half * t) for t, v in zip(x, weights)
            )
            with np.errstate(over="ignore", invalid="ignore"):
                off = direct._off(k, ends)
            assert abs(found / exact - 1) <= off


def test_the_gap_allows_for_the_sums(monkeypatch):
    """Corollary 2: sums that may be far off show nothing, and ones that may
    be a little off a larger gap."""
    units = units_of(sample(1))
    with np.errstate(all="ignore"):
        at, look, _ = direct._climb(units, direct._start(units), 1e-10)
        known = direct._short_by(units, at, look)
        gaps = []
        for off in (1e-12, 1e-10, 1e-5):
            monkeypatch.setattr(direct, "_off", lambda k, net, off=off: off)
            gaps.append(direct._short_by(units, at, look))
    assert known < gaps[0] < 1e-9 and gaps[2] is None
    assert gaps[1] is None or gaps[1] > gaps[0]


@pytest.mark.parametrize(
    "data",
    [
        # one failure, and more running than failed
        {"x": [5, 8, 9], "c": [0, 1, 1]},
        {"x": [5, 6, 10], "c": [0, 1, 1], "n": [1, 500, 500]},
        {"x": [5, 6, 10, 2], "c": [0, 0, 1, 1], "n": [1, 1, 100000, 50]},
        # ties
        {"x": [5, 5, 5, 8], "c": [0, 0, 1, 1]},
        {"x": [5, 5, 7, 7, 7], "c": [0, 1, 0, 1, 1]},
        # ages near to one another, and of any size
        {"x": [1e6, 1e6 + 1, 1e6 + 3, 1e6 + 2], "c": [0, 0, 0, 1]},
        {"x": [1e-100, 3e-100, 2e-100], "c": [0, 0, 1]},
        {"x": [1e100, 3e100, 2e100], "c": [0, 0, 1]},
        {"x": [1e-9, 1.0, 1e3, 2.0], "c": [0, 0, 0, 1]},
        # running since long before the failures, and at the age 0
        {"x": [100, 120, 1e-6], "c": [0, 0, 1]},
        {"x": [100, 120, 90, 0], "c": [0, 0, 1, 1]},
    ],
)
def test_data_far_out(data, monkeypatch):
    data = {**data, "n": np.array(data.get("n", [1] * len(data["x"])), int)}
    found = sp.Gamma.fit(**data)
    before = searched(monkeypatch, data)
    assert found.optimizer == "direct" and found.maximum == "verified"
    size = max(1.0, abs(before.neg_ll()))
    assert found.neg_ll() <= before.neg_ll() + 1e-9 * size


def test_ages_that_agree_to_nine_digits():
    """A shape of 1e17: the running units are looked at from the failures'
    mean, and the law is a normal curve there."""
    z = np.array([-13.0, -6, -2, 0, 1, 5, 9, 14])
    failed = np.array([1, 1, 0, 1, 1, 0, 1, 0]) > 0
    # (whole steps of the last digits, so that the differences are exact)
    x = 1.0 + 2.0**-32 * z
    found = direct.best_gamma(x, failed, np.ones(8))
    k, rate = found.params
    plain = sp.Normal.fit(z, c=np.where(failed, 0, 1))
    assert k**-0.5 * 2**32 == pytest.approx(plain.params[1], rel=1e-6)
    assert (k / rate - 1) * 2**32 == pytest.approx(plain.params[0], abs=1e-3)


@pytest.mark.parametrize("x, c", [([5, 5], [0, 0]), ([5, 3, 5], [0, 1, 1])])
def test_one_age_that_explains_every_row_is_refused(x, c):
    """Theorem 2 (i)."""
    failed = np.array(c) == 0
    assert (
        direct.best_gamma(np.array(x, float), failed, np.ones(len(x))) is None
    )
    with pytest.raises(NoFiniteMaximumError):
        sp.Gamma.fit(x, c=c)


def test_other_fits_are_searched_for():
    x, c = [2, 3, 4, 5, 7], [0, 0, 1, 0, 1]
    assert sp.Gamma.fit(x).optimizer == "direct"
    assert sp.Gamma.fit(x, c=c).optimizer == "direct"
    with direct_shape.by_a_search():
        assert sp.Gamma.fit(x, c=c).optimizer != "direct"
    for option in (
        {"tl": 1},
        {"tr": 20},
        {"fixed": {"alpha": 2.0}},
        {"lfp": True},
        {"hr": 2.0},
    ):
        assert sp.Gamma.fit(x, c=c, **option).optimizer != "direct", option
    assert sp.Gamma.fit(x, c=[0, 0, -1, 0, 1]).optimizer != "direct"
    ranges = [[2, 3], [3, 3], [4, 6], [5, 5], [7, 7]]
    assert sp.Gamma.fit(ranges, c=[2, 0, 2, 0, 1]).optimizer != "direct"
    zeros = sp.Gamma.fit([0, *x], c=[0, *c], zi=True)
    assert zeros.optimizer != "direct"


def test_a_law_of_the_users_own_is_searched_for():
    mine = a_law_of_ones_own(sp.Gamma)
    data = sp.SurpyvalData([2, 3, 4, 5, 7], c=[0, 0, 1, 0, 1])
    assert direct_shape.solve(sp.Gamma, data) is not None
    assert direct_shape.solve(mine, data) is None


def test_weights_that_differ_are_not_passed_over(monkeypatch):
    data = {"x": [1.4, 5.5, 5.9, 3.0], "c": [1, 0, 0, 0]}
    apart = sp.Gamma.fit(**data, w=[2.0, 1.0, 3.0, 0.5])
    assert apart.optimizer != "direct"
    # weights that are all the same say nothing
    plain, alike = sp.Gamma.fit(**data), sp.Gamma.fit(**data, w=[2.5] * 4)
    assert plain.optimizer == alike.optimizer == "direct"
    np.testing.assert_allclose(alike.params, plain.params, rtol=1e-12)
    before = searched(monkeypatch, {**data, "w": [2.5] * 4})
    assert alike.neg_ll() == pytest.approx(before.neg_ll(), rel=1e-9)
    np.testing.assert_allclose(
        alike.standard_errors(), before.standard_errors(), rtol=1e-3
    )


@pytest.mark.parametrize("c, number", [([0] * 5, 1), ([0, 0, 1, 0, 1], 3)])
def test_it_names_the_theorem_that_it_rests_on(c, number):
    answer = sp.Gamma.fit([2, 3, 4, 5, 7], c=c).maximum_check()
    assert answer.status == "proven" and answer.maximum_exists
    assert answer.theorem == f"proofs/gamma_direct: Theorem {number}"
    # (called proven once somebody has read it)
    read = is_read(answer.theorem)
    assert ("written, not read yet" in repr(answer)) is not read


def test_a_saved_model_and_what_is_asked_of_it():
    model = sp.Gamma.fit(**sample(3))
    again = sp.from_dict(model.to_dict())
    assert again.maximum == "verified"
    assert again.maximum_gap == model.maximum_gap
    np.testing.assert_array_equal(again.params, model.params)
    for method in ("wald", "lr"):
        low, high = np.ravel(model.param_cb("alpha", method=method))
        assert low < model.params[0] < high


def test_many_units_are_looked_at_in_groups_first(monkeypatch):
    rng = np.random.default_rng(2)
    x, end = rng.gamma(3, 2, 6000), rng.gamma(3, 2, 6000)
    failed, x = x <= end, np.minimum(x, end)
    seen, look = [], direct._look

    def kept(units, at):
        seen.append(len(units.running))
        return look(units, at)

    monkeypatch.setattr(direct, "_look", kept)
    found = direct.best_gamma(x, failed, np.ones(6000))
    assert found.looks == len(seen) and seen.count(np.sum(~failed)) <= 4
    monkeypatch.setattr(direct, "_MANY", INF)
    plain = direct.best_gamma(x, failed, np.ones(6000))
    np.testing.assert_allclose(found.params, plain.params, rtol=1e-11)
