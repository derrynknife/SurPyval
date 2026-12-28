"""Every peak of a Logistic or LogLogistic likelihood on truncated data
(``fitters/_logistic_peaks``, ``docs/proofs/logistic_peaks.rst``, #2390)."""

import json
import warnings
from fractions import Fraction

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric.fitters import _logistic_peaks as lp

inf = np.inf

#: Failures at known ages with two ages of entry, and two peaks
TWO = {"x": [15.0, 4.0], "n": [10, 1], "tl": [10.0, 1.0]}
PEAKS = [((14.02903, 6.27098), -29.311028), ((5.62936, 2.76857), -29.514198)]


def _quietly(fit, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit(*args, **kwargs)


def _rows(seed):
    """Rows of every kind, in windows of every kind."""
    rng = np.random.default_rng([2390, 21, seed])
    n = int(rng.integers(3, 9))
    x = np.exp(rng.uniform(0, 4, n))
    c = rng.choice([-1, 0, 1, 2], n)
    return {
        "x": np.c_[x, np.where(c == 2, 1.4 * x, x)],
        "c": c,
        "n": rng.integers(1, 40, n),
        "tl": np.where(rng.random(n) < 0.6, x * rng.random(n), 0.0),
        "tr": np.where(rng.random(n) < 0.5, x * (1.5 + rng.random(n)), inf),
    }


def _on_the_log(data):
    with np.errstate(divide="ignore"):
        ends = {k: np.log(data[k]) for k in ("x", "tl", "tr") if k in data}
    return {**data, **ends}


@pytest.mark.parametrize("name", ["LogLogistic", "Logistic"])
def test_the_higher_of_two_is_the_fit_and_the_other_is_told(name):
    data = TWO if name == "LogLogistic" else _on_the_log(TWO)
    with pytest.warns(UserWarning, match="nearly as well") as said:
        model = getattr(sp, name).fit(**data)
    assert len(said) == 1 and "0.203 lower" in str(said[0].message)
    assert model.maximum == "verified"
    (other,) = model.other_peaks
    assert other.below == pytest.approx(0.2031703, abs=1e-6)
    for params, (known, _) in zip((model.params, other.params), PEAKS):
        if name == "Logistic":
            known = np.log(known[0]), 1 / known[1]
        np.testing.assert_allclose(params, known, rtol=1e-5)
    if name == "LogLogistic":
        assert -model.neg_ll() == pytest.approx(PEAKS[0][1], abs=1e-6)


#: Failures through windows on which a fit stopped at a lower peak, "not
#: proven", without a word: the Logistic on both, the LogLogistic on the first
WRONG = [
    (
        {
            "x": [34.01, 1.5, 14.88],
            "n": [2, 41, 30],
            "tl": [23.18, 0.85, 12.57],
            "tr": [91.11, 2.16, 15.76],
        },
        (1.50534, 10.61575),
        (39.2456, 2.19428),
        5.390012,
    ),
    (
        {
            "x": [2.03, 90.92],
            "n": [37, 4],
            "tl": [1.03, 79.06],
            "tr": [2.19, 126.97],
        },
        (2.030245, 71.77045),
        (88.95482, 14.09899),
        19.952189,
    ),
]


@pytest.mark.parametrize("name", ["LogLogistic", "Logistic"])
@pytest.mark.parametrize("data, best, lower, below", WRONG)
def test_a_peak_that_was_the_wrong_one(name, data, best, lower, below):
    if name == "Logistic":
        data = _on_the_log(data)
        best, lower = ((np.log(p), 1 / q) for p, q in (best, lower))
    # (so much lower that the data tell them apart: nothing to warn of)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = getattr(sp, name).fit(**data)
    np.testing.assert_allclose(model.params, best, rtol=1e-4)
    (other,) = model.other_peaks
    np.testing.assert_allclose(other.params, lower, rtol=1e-4)
    assert other.below == pytest.approx(below, abs=1e-5)
    assert model.maximum == "verified"


@pytest.mark.parametrize("name", ["LogLogistic", "Logistic"])
@pytest.mark.parametrize("seed", range(12))
def test_the_likelihood_and_its_derivatives(name, seed):
    data = _rows(seed)
    if name == "Logistic":
        data = _on_the_log(data)
    data = sp.SurpyvalData(**data)
    ages = lp.ages_of(getattr(sp, name), data)
    assert ages is not None
    h = 1e-5
    for b, a in ((0.4, 0.1), (3.0, -1.0), (20.0, 4.0)):
        own = getattr(sp, name)._neg_ll_func(
            data, *lp.params_at(ages, b, a), 0.0, 0.0, 1.0
        )
        at = lp._parts(
            ages,
            b + h * np.array([0, 1, -1, 0, 0]),
            a + h * np.array([0, 0, 0, 1, -1]),
        )
        assert at[0][0] == pytest.approx(-float(own), rel=1e-9, abs=1e-9)
        for of, by, which in ((0, 1, 1), (0, 3, 2), (1, 1, 3), (1, 3, 4)):
            steps = (at[of][by] - at[of][by + 1]) / (2 * h)
            assert at[which][0] == pytest.approx(steps, rel=1e-4, abs=1e-4)
        steps = (at[2][3] - at[2][4]) / (2 * h)
        assert at[5][0] == pytest.approx(steps, rel=1e-4, abs=1e-4)


def _zeros_above_0(poly):
    """The number of different zeros above 0 of a polynomial in fractions, the
    highest power first and not 0 at 0, by Sturm's theorem."""

    def rest(top, under):
        top = list(top)
        while len(top) >= len(under):
            by = top[0] / under[0]
            top = [
                u - by * (under[i] if i < len(under) else 0)
                for i, u in enumerate(top)
            ][1:]
        while top and top[0] == 0:
            top = top[1:]
        return top

    degree = len(poly) - 1
    chain = [poly, [u * (degree - i) for i, u in enumerate(poly[:-1])]]
    while chain[-1]:
        chain.append([-u for u in rest(*chain[-2:])])
    chain = chain[:-1]

    def changes(values):
        signs = [v > 0 for v in values if v != 0]
        return sum(p != q for p, q in zip(signs, signs[1:]))

    # (at 0 the last number of each, at infinity the first)
    return changes([p[-1] for p in chain]) - changes([p[0] for p in chain])


def test_sturm_s_count():
    # (m - 1)(m - 2)(m + 3), and m^2 + 1
    F = Fraction
    assert _zeros_above_0([F(1), F(0), F(-7), F(6)]) == 2
    assert _zeros_above_0([F(1), F(0), F(1)]) == 0


@pytest.mark.parametrize("seed", range(40))
def test_no_more_best_scales_than_signs_change(seed):
    # Lemma 1, in fractions: h_1 times the product of all m + e
    rng = np.random.default_rng([2390, 22, seed])
    many = int(rng.integers(3, 8))
    e = [Fraction(int(v)) for v in np.cumsum(rng.integers(1, 9, many))]
    g = [int(v) for v in rng.choice([-3, -2, -1, 1, 2, 3], many)]
    total = [Fraction(0)] * many
    for i in range(many):
        part = [Fraction(g[i])]
        for at in e[:i] + e[i + 1 :]:
            part = [
                u + at * w for u, w in zip([*part, 0], [Fraction(0), *part])
            ]
        total = [u + w for u, w in zip(total, part)]
    while total and total[0] == 0:
        total = total[1:]
    while total and total[-1] == 0:
        total = total[:-1]
    signs = np.sign(g)
    assert _zeros_above_0(total) <= np.sum(signs[1:] != signs[:-1])


def test_as_many_best_scales_as_theorem_2_builds():
    K, D = 4, 12.0
    n = np.array([1, 2, 4, 8])
    i = np.arange(1, K + 1)
    data = sp.SurpyvalData(x=(2 * i + 1) * D, n=n, tl=2 * i * D)
    ages = lp.ages_of(sp.Logistic, data)
    assert lp.sign_changes(ages) == 2 * K - 1
    best = lp._best_places(ages, np.array([ages.wide]))
    assert len(best.a) == K


def test_one_best_scale_where_every_entry_is_before_every_end():
    data = sp.SurpyvalData(x=[5.0, 6, 7, 9], c=[0, 1, 0, 0], tl=[1, 2, 3, 4])
    ages = lp.ages_of(sp.LogLogistic, data)
    assert lp.sign_changes(ages) == 1
    b = np.logspace(-2, 2, 50)
    best = lp._best_places(ages, b)
    assert len(np.unique(best.of)) == len(best.of)


@pytest.mark.parametrize("seed", range(10))
def test_no_climb_finds_another_peak(seed):
    rng = np.random.default_rng([2390, 23, seed])
    n = int(rng.integers(2, 6))
    x = np.exp(rng.uniform(0, 5, n))
    data = {"x": x, "n": rng.integers(1, 60, n)}
    data["tl"] = x * rng.uniform(0.3, 0.97, n)
    ages = lp.ages_of(sp.LogLogistic, sp.SurpyvalData(**data))
    found = [p for p, _ in lp.every_peak(ages)]
    b = np.exp(rng.uniform(-3, 5, 400))
    with np.errstate(all="ignore"):
        b, a, _, top = lp._climb(ages, b, b * rng.uniform(-0.7, 0.7, 400))
    for i in np.flatnonzero(top):
        params = lp.params_at(ages, b[i], a[i])
        assert any(np.allclose(params, p, rtol=1e-3) for p in found)


def test_a_steep_peak_is_climbed_from_anywhere_near():
    # (at a shape of 398, with the place all but tied to it, the steps came to
    # an end before the top)
    data = sp.SurpyvalData(
        x=[65.2, 21.3], n=[28, 32], tl=[64.8, 20.0], tr=[inf, 21.31]
    )
    ages = lp.ages_of(sp.LogLogistic, data)
    ((params, value),) = lp.every_peak(ages)
    b, a = lp.member_at(ages, params)
    for more in np.linspace(-0.2, 0.2, 9):
        to = np.array([b * np.exp(more)])
        at = lp._best_places(ages, to)
        k = [int(np.argmax(lp.likelihood(ages, to[at.of], at.a)))]
        with np.errstate(all="ignore"):
            _, _, found, top = lp._climb(ages, to[at.of[k]], at.a[k])
        assert top[0] and found[0] == pytest.approx(value, abs=1e-9)


def test_a_slope_that_levels_off_is_no_peak():
    # As the scale falls to 0 the likelihood rises to a limit
    data = sp.SurpyvalData(
        x=[3.0, 5.0, 9.0], c=[1, 1, 0], tl=[1.0, 2.0, 0.5], tr=[inf, inf, 9.5]
    )
    ages = lp.ages_of(sp.LogLogistic, data)
    b = np.repeat([0.5, 2.0, 8.0], 40)
    a = np.tile(np.linspace(-60, 60, 40), 3)
    with np.errstate(all="ignore"):
        b, a, _, top = lp._climb(ages, b, a)
    for i in np.flatnonzero(top):
        params = lp.params_at(ages, b[i], a[i])
        assert 1e-6 < params[0] < 1e6


def test_who_is_not_asked(monkeypatch):
    def never(*args):
        raise AssertionError("asked")

    monkeypatch.setattr(lp, "every_peak", never)
    x, c = [2.0, 3, 4, 5, 9], [0, 0, 1, 0, 1]
    for fit in (
        lambda: sp.LogLogistic.fit(x, c=c),
        # One age of entry, and its mirror image
        lambda: sp.LogLogistic.fit(x, c=c, tl=1.0),
        lambda: sp.LogLogistic.fit(x, c=[0, 0, -1, 0, 0], tr=10.0),
        # Not covered
        lambda: sp.LogLogistic.fit(x, tl=[1, 1, 3, 3, 3], lfp=True),
        lambda: sp.LogLogistic.fit(x, tl=[1, 1, 3, 3, 3], fixed={"beta": 2.0}),
    ):
        assert _quietly(fit).other_peaks == []


def test_a_search_that_fails_leaves_the_fit(monkeypatch):
    data = {"x": [3.0, 4, 5, 7], "tl": [1.0, 2, 3, 6]}
    model = _quietly(sp.LogLogistic.fit, **data)

    def fails(ages, between=None):
        raise FloatingPointError("no")

    monkeypatch.setattr(lp, "every_peak", fails)
    again = _quietly(sp.LogLogistic.fit, **data)
    np.testing.assert_allclose(again.params, model.params, rtol=1e-6)
    # (the ceiling is worked out without it)
    assert again.maximum == "verified" and again.other_peaks == []


def test_many_ages_are_put_together_to_look():
    rng = np.random.default_rng(2390)
    data = {k: np.repeat(v, 400) for k, v in TWO.items() if k != "n"}
    data["n"] = np.repeat(TWO["n"], 400)
    data["x"] = data["x"] * np.exp(1e-4 * rng.normal(size=800))
    ages = lp.ages_of(sp.LogLogistic, sp.SurpyvalData(**data))
    assert len(ages.y) > lp._MANY
    found = lp.every_peak(ages)
    assert len(found) == 2
    for (params, _), (known, _) in zip(found, PEAKS):
        np.testing.assert_allclose(params, known, rtol=1e-2)


def test_weights_a_saved_model_and_a_bound():
    model = _quietly(sp.LogLogistic.fit, **TWO)
    weighted = _quietly(sp.LogLogistic.fit, **TWO, w=[2.0, 2.0])
    one, two = model.other_peaks[0], weighted.other_peaks[0]
    assert two.below == pytest.approx(2 * one.below, rel=1e-6)
    back = sp.from_dict(json.loads(json.dumps(model.to_dict())))
    assert back.other_peaks[0].params.tolist() == one.params.tolist()
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        low, high = np.ravel(model.cb(12.0, method="lr"))
    there = float(sp.LogLogistic.from_params(one.params).sf(12.0))
    told = any("leaves out" in str(w.message) for w in said)
    assert told == (not low <= there <= high)
