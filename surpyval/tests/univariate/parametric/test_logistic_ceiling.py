"""The ceiling over every Logistic or LogLogistic on truncated data
(``fitters/_logistic_ceiling``, ``docs/proofs/logistic_peaks.rst``, Theorems 4
to 8, #2390)."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric.fitters import _logistic_ceiling as lc
from surpyval.univariate.parametric.fitters import _logistic_peaks as lp
from surpyval.univariate.parametric.fitters import mle

inf = np.inf


def _rows(seed):
    """Rows of every kind, in windows of every kind."""
    rng = np.random.default_rng([2390, 31, seed])
    n = int(rng.integers(3, 10))
    x = np.exp(rng.uniform(0, 4, n))
    c = rng.choice([-1, 0, 1, 2], n) if seed % 2 else np.zeros(n, dtype=int)
    return {
        "x": np.c_[x, np.where(c == 2, 1.4 * x, x)],
        "c": c,
        "n": rng.integers(1, 40, n),
        "tl": np.where(rng.random(n) < 0.7, x * rng.random(n), 0.0),
        "tr": np.where(rng.random(n) < 0.4, x * (1.5 + rng.random(n)), inf),
    }


def _ages(data):
    return lp.ages_of(sp.LogLogistic, sp.SurpyvalData(**data))


def _no_member_above(ages, place, b, a, top):
    value = lp.likelihood(ages, b, a + b * place)
    # (what the likelihood itself loses to rounding)
    level = 1e-12 * np.maximum(1.0, np.abs(value))
    assert np.all((value <= top + level) | (b <= 0))


@pytest.mark.parametrize("seed", range(16))
def test_no_member_is_above_the_bound_of_its_box(seed):
    ages, rng = _ages(_rows(seed)), np.random.default_rng([2390, 32, seed])
    place, m = rng.uniform(-0.5, 0.5), 200
    b = np.exp(rng.uniform(-4, 5, m))
    h = b * rng.uniform(0, 0.95, m) * 10.0 ** -rng.integers(0, 4, m)
    a = rng.uniform(-1, 1, m) * (b + 10)
    k = 10.0 ** rng.uniform(-3, 1.5, m)
    s = lc._sum_of(ages, place)
    with np.errstate(all="ignore"):
        top, middle = lc._over_boxes(s, b, h, a, k)
    assert np.all(middle <= lp.likelihood(ages, b, a + b * place))
    for _ in range(40):
        # (at the corners and on the edges as well)
        x, y = np.clip(rng.uniform(-1.5, 1.5, (2, m)), -1, 1)
        _no_member_above(ages, place, b + h * x, a + k * y, top)


@pytest.mark.parametrize("seed", range(16))
def test_no_member_is_above_the_bound_of_an_edge(seed):
    ages, rng = _ages(_rows(seed)), np.random.default_rng([2390, 33, seed])
    place, m = rng.uniform(-0.5, 0.5), 400
    s = lc._sum_of(ages, place)
    first, last = s.y[0], s.y[-1]
    with np.errstate(all="ignore"):
        for b0 in (0.01, 0.3, 1.0):
            b = b0 * rng.random(m) ** 3 + 1e-9
            a = rng.uniform(-20, 20, m)
            _no_member_above(ages, place, b, a, lc._small(s, b0))
        for b1 in (5.0, 50.0, 500.0):
            b = b1 * np.exp(rng.exponential(1, m) * (rng.random(m) < 0.8))
            a = b * rng.uniform(first - 0.1, last + 0.1, m)
            top = lc._above(s, lc._large(s), b1)
            _no_member_above(ages, place, b, a, top)
        b = np.exp(rng.uniform(-3, 4, m))
        h = b * rng.uniform(0, 0.9, m)
        for far in (1.0, 5.0):
            top = lc._beside(s, b, h, far)
            at = b + h * np.clip(rng.uniform(-1.5, 1.5, m), -1, 1)
            more = far + rng.exponential(3, m) * (rng.random(m) < 0.8)
            for a in (at * first - more, at * last + more):
                _no_member_above(ages, place, at, a, top)


def test_the_highest_of_a_parabola_on_a_rectangle():
    rng = np.random.default_rng(2390)
    m = 500
    g, J = rng.normal(size=(2, m)), rng.normal(size=(3, m))
    J[:, ::2] = -np.abs(J[:, ::2]) * np.array([[2], [0.3], [2]])
    h, k = rng.uniform(0.01, 3, (2, m))
    with np.errstate(all="ignore"):
        top = lc._highest_on(tuple(g), tuple(J), h, k)
    x, y = np.meshgrid(np.linspace(-1, 1, 201), np.linspace(-1, 1, 201))
    for i in range(m):
        p, q = x * h[i], y * k[i]
        value = g[0, i] * p + g[1, i] * q + J[1, i] * p * q
        value += 0.5 * (J[0, i] * p * p + J[2, i] * q * q)
        best = float(np.max(value))
        assert best <= top[i] + 1e-12
        assert top[i] - best < 2e-3 * (1 + abs(best))


@pytest.mark.parametrize("name", ["LogLogistic", "Logistic"])
@pytest.mark.parametrize("seed", range(12))
def test_a_fit_is_proven_or_has_no_maximum(name, seed):
    data = _rows(seed)
    if name == "Logistic":
        with np.errstate(divide="ignore"):
            data.update({k: np.log(data[k]) for k in ("x", "tl", "tr")})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = getattr(sp, name).fit(**data)
    if model.maximum == "no finite maximum":
        return
    assert model.maximum == "verified"
    assert 0 <= model.maximum_gap <= 1e-6
    # and no member of many is higher
    ages = lp.ages_of(model.dist, model.surv_data)
    rng = np.random.default_rng([2390, 34, seed])
    b = np.exp(rng.uniform(-3, 5, 2000))
    value = lp.likelihood(ages, b, b * rng.uniform(-0.8, 0.8, 2000))
    assert np.max(value) <= -model.neg_ll() + 1e-6


def test_a_lower_peak_is_not_proven():
    ages = _ages({"x": [15.0, 4.0], "n": [10, 1], "tl": [10.0, 1.0]})
    (best, top), (other, low) = lp.every_peak(ages)
    assert lc.prove(ages, top, *lp.member_at(ages, best)).gap <= 1e-6
    said = lc.prove(ages, low, *lp.member_at(ages, other))
    assert said.gap is None and said.why == "another member is higher"
    # nor a fit beside its peak
    b, a = lp.member_at(ages, best)
    beside = float(lp.likelihood(ages, b * 1.01, a)[0])
    assert beside < top - 2e-6
    assert lc.prove(ages, beside, b * 1.01, a).gap is None


def test_no_more_work_than_allowed():
    ages = _ages({"x": [15.0, 4.0], "n": [10, 1], "tl": [10.0, 1.0]})
    best, top = lp.every_peak(ages)[0]
    at = lp.member_at(ages, best)
    none = lc.prove(ages, top, *at, most=100)
    assert none.gap is None and none.work == 0 and "work" in none.why
    some = lc.prove(ages, top, *at)
    assert 0 < some.work < 2e6


def test_level_with_a_simpler_law_nothing_is_proven():
    # In shut windows the law tends to a power law as its place runs off, and
    # no edge is lower than that
    x = np.array([1.2, 2.5, 3.0, 7.0])
    ages = _ages({"x": x, "tl": x - 0.2, "tr": x + 0.2})
    limit = float(np.max(lp.likelihood(ages, np.linspace(0.1, 5, 99), 60.0)))
    said = lc.prove(ages, limit - 1e-3, 1.0, 0.0)
    assert said.gap is None and said.why == "a simpler law is near"


def test_the_answer_on_request_names_the_theorems():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.LogLogistic.fit([15.0, 4.0], n=[10, 1], tl=[10.0, 1.0])
    check = model.maximum_check()
    assert check.status == "proven"
    assert check.theorem.startswith("proofs/logistic_peaks: Theorems 4")


def test_a_thousand_rows_are_proven_at_the_fit():
    rng = np.random.default_rng(2390)
    x = np.sort(10 * (1 / rng.random(1000) - 1) ** (1 / 3))
    model = sp.LogLogistic.fit(x, tl=0.9 * x * rng.random(1000))
    assert model.maximum == "verified" and model.other_peaks == []


def test_where_nothing_lower_than_50_is_lost():
    # The search between two shapes finds what the search everywhere does
    for seed in range(12):
        ages = _ages(_rows(seed))
        near = lp.every_peak(ages, lc.where_to_look(ages))
        every = lp.every_peak(ages)
        if not every:
            assert not near
            continue
        every = [one for one in every if one[1] > every[0][1] - 50]
        assert len(near) >= len(every)
        for (p, _), (q, _) in zip(near, every):
            np.testing.assert_allclose(p, q, rtol=1e-5)


@pytest.mark.parametrize("name", ["LogLogistic", "Logistic"])
def test_only_the_fit_that_was_asked_for_is_proven(name, monkeypatch):
    # A refit's label is read by nobody, nor that of another model's start.
    # Each looks for the highest peak once, as those of the other families do
    rng = np.random.default_rng([2390, 35])
    x = 10 * rng.weibull(3, 30) + 0.5
    data, Z = {"x": x, "tl": 0.9 * x * rng.random(30)}, rng.normal(size=30)
    calls = {"proof": 0, "search": 0}

    def counted(kind, function):
        def count(*args, **kwargs):
            calls[kind] += 1
            return function(*args, **kwargs)

        return count

    monkeypatch.setattr(lc, "prove", counted("proof", lc.prove))
    monkeypatch.setattr(lp, "every_peak", counted("search", lp.every_peak))
    dist = getattr(sp, name)

    def during(run):
        calls.update(proof=0, search=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = run()
        return out, calls["proof"], calls["search"]

    model, *made = during(lambda: dist.fit(**data))
    assert made == [1, 1] and model.maximum == "verified"
    _, *made = during(
        lambda: model.cb([5.0], method="bootstrap", n_boot=12, random_state=1)
    )
    assert made == [0, 12]
    _, *made = during(lambda: sp.AFT(dist).fit(Z=Z[:, None], **data))
    assert made == [0, 1]
    # A bound or a printout of the fit asks for neither again
    _, *made = during(lambda: (model.cb([5.0], method="lr"), repr(model)))
    assert made == [0, 0]


def test_a_fit_that_ends_short_of_its_top_is_taken_there(monkeypatch):
    # With 86,000 units the search ends 2.4e-6 short: too far for a proof
    data = {
        "x": [1.5, 1.8, 1.6, 49.1],
        "n": [1151, 25501, 56489, 3001],
        "tl": [1.2, 0.6, 1.1, 28.4],
    }
    model = sp.LogLogistic.fit(**data)
    assert model.maximum == "verified"
    monkeypatch.setattr(mle, "_to_the_top_beside", lambda *args: None)
    short = sp.LogLogistic.fit(**data)
    assert short.maximum == "not proven"
    assert 1e-6 < short.neg_ll() - model.neg_ll() < 1e-5
    np.testing.assert_allclose(short.params, model.params, rtol=1e-4)


def test_a_failure_at_the_very_end_of_its_window():
    # (one at its own entry age is refused before any fit)
    data = {"x": [2.0, 3.5, 5.0, 9.0], "tl": [0.5, 1.0, 3.0, 4.0]}
    data["tr"] = [inf, 7.0, inf, 9.0]
    surv = sp.SurpyvalData(**data)
    ages = lp.ages_of(sp.LogLogistic, surv)
    for params in ([4.0, 2.0], [7.0, 0.6], [5.0, 9.0]):
        own = sp.LogLogistic._neg_ll_func(surv, *params, 0.0, 0.0, 1.0)
        value = lp.likelihood(ages, *lp.member_at(ages, params))[0]
        assert value == pytest.approx(-float(own), rel=1e-12)
    assert sp.LogLogistic.fit(**data).maximum == "verified"


@pytest.mark.parametrize("seed", range(12))
def test_the_allowance_for_rounding_against_40_digits(seed):
    # The value at the middle of a box, of the ages themselves: their logs are
    # rounded, and a few units in the last digit of one count 1e5 times here
    mp = pytest.importorskip("mpmath")
    rng = np.random.default_rng([2390, 36, seed])
    n = int(rng.integers(3, 10))
    x = np.exp(rng.uniform(0, 4, n))
    data = {"x": x, "n": np.round(10 ** rng.uniform(0, 5, n)).astype(int)}
    data["tl"] = x * (1 - 10.0 ** -rng.integers(1, 7, n))
    ages, place = _ages(data), rng.uniform(-0.5, 0.5)
    s = lc._sum_of(ages, place)
    with mp.workdps(40):
        logs = [
            [mp.log(mp.mpf(float(v))) for v in data[k]]
            for k in data
            if k != "n"
        ]
        for _ in range(5):
            b = float(np.exp(rng.uniform(-2, 5)))
            a = float(rng.uniform(-1, 1) * (b + 5))
            # (the member itself: its shape and the log of its scale)
            shape = mp.mpf(b) / mp.mpf(ages.wide)
            where = mp.mpf(ages.middle) + mp.mpf(ages.wide) * (
                mp.mpf(a) / mp.mpf(b) + mp.mpf(place)
            )
            exact = mp.mpf(0)
            for y, low, many in zip(*logs, data["n"]):
                z, c = shape * (y - where), shape * (low - where)
                one = mp.log(shape) - y + z - 2 * mp.log1p(mp.exp(z))
                exact += int(many) * (one + mp.log1p(mp.exp(c)))
            tiny = np.array([1e-13 * b])
            _, middle = lc._over_boxes(
                s, np.array([b]), tiny, np.array([a]), tiny
            )
            allowed = lc._allowed(s, np.array([b]), np.array([abs(a)]))
            value = float(middle[0] + allowed[0])
            assert abs(float(mp.mpf(value) - exact)) < 0.25 * allowed[0]


def test_what_too_few_digits_or_too_many_boxes_say():
    x, tl = np.array([3.0, 3.1, 40.0]), np.array([2.9, 2.0, 39.0])
    ages = _ages({"x": x, "tl": tl, "n": [10**7, 10**7, 10**7]})
    b, a = 200.0, 0.0
    level = float(lp.likelihood(ages, b, a)[0])
    said = lc.prove(ages, level, b, a)
    assert said.gap is None and said.work == 0 and "too few digits" in said.why
    # (few ages: the boxes and not the ages are the work, and they are stopped)
    ages = _ages({"x": [15.0, 4.0], "n": [10, 1], "tl": [10.0, 1.0]})
    best, top = lp.every_peak(ages)[0]
    said = lc.prove(ages, top, *lp.member_at(ages, best), within=1e-13)
    assert said.gap is None


def test_next_to_0_the_curl_is_on_the_right_side():
    mp = pytest.importorskip("mpmath")
    t = np.array([1e-7, 1e-5, 9.9e-5, 1.1e-4, 0.1, 3.0, 800.0])
    above, below = lc._curl(t, 0.0), lc._curl(t, 1.0 / 12.0)
    for v, high, low in zip(t, above, below):
        with mp.workdps(40):
            half = mp.mpf(float(v)) / 2
            true = (half / mp.sinh(half)) ** 2
            assert float(high - true) > -1e-14 and float(low - true) < 1e-14


def test_a_likelihood_level_along_its_top_is_proven():
    # The place can be anywhere in a gap between the ages, to the last digit:
    # no peak is told from the rest, and none of the others is higher
    data = {
        "x": [[2.0849, 3.1273], [4.1911] * 2, [113.8446] * 2]
        + [[12.9775] * 2, [50.7258] * 2],
        "c": [2, 1, -1, -1, 1],
        "n": [1, 1, 19, 31, 1],
        "tl": [0, 4.0423, 75.0338, 12.7121, 47.7105],
        "tr": [inf, inf, inf, 165.778, 157.2623],
    }
    model = sp.LogLogistic.fit(**data)
    assert lp.every_peak(lp.ages_of(sp.LogLogistic, model.surv_data)) == []
    assert model.maximum == "verified" and model.other_peaks == []
