"""Rows in windows with next to no chance, by formulas
(``_far_windows``), against the way with autograd's slopes and against
many digits."""

import warnings

import numpy as np
import pytest
from scipy.stats import chi2

import surpyval as sp
from surpyval._likelihood_ratio import engine
from surpyval.univariate.parametric import _far_windows as far
from surpyval.utils.normal import log_ndtr_apart, log_ratio, ratio_raw

INF = np.inf
#: For each law, parameters far above and far below the ages from 1 to 3
LAWS = {
    "Weibull": [(0.6, 12.0), (np.exp(3.0), 4e4)],
    "Gumbel": [(0.8, 0.12), (3.5, 1e-4)],
    "GumbelLEV": [(3.2, 0.12), (0.5, 1e-4)],
    "Logistic": [(0.5, 3e-5), (3.5, 3e-5)],
    "LogLogistic": [(0.6, 4e4), (3.5, 4e4)],
    "Normal": [(0.5, 3e-3), (3.5, 3e-3)],
    "LogNormal": [(-0.5, 2e-3), (1.3, 2e-3)],
}


def rows(seed, units=6):
    rng = np.random.default_rng([seed, 41])
    a, b = np.sort(rng.uniform(1, 3, (2, units)), axis=0)
    x = a + 0.3 * (b - a)
    c = rng.choice([0, 1, -1, 2], units)
    ages = np.column_stack([x, np.where(c == 2, x + 0.2 * (b - a), x)])
    return sp.SurpyvalData(
        ages,
        c=c,
        n=rng.integers(1, 4, units),
        tl=np.where(rng.random(units) < 0.8, a, -INF),
        tr=np.where(rng.random(units) < 0.8, b, INF),
    )


@pytest.mark.parametrize("name", LAWS)
@pytest.mark.parametrize("which", [0, 1])
def test_it_is_what_the_general_way_gives(name, which, monkeypatch):
    law, params = getattr(sp, name), LAWS[name][which]
    asked = []
    formulas = far.ll_far_out

    def spy(*given):
        asked.append(formulas(*given))
        return asked[-1]

    for seed in range(12):
        data = rows(seed)
        for gamma, hr in ((0.0, 1.0), (0.0, 1.7)):
            args = (data, *params, gamma, 0.0, 1.0)
            monkeypatch.setattr(far, "ll_far_out", spy)
            found = law._neg_ll_func(*args, hr=hr)
            monkeypatch.setattr(far, "ll_far_out", lambda *given: None)
            before = law._neg_ll_func(*args, hr=hr)
            if np.isfinite(before):
                assert found == pytest.approx(before, rel=1e-12)
    assert sum(value is not None for value in asked) > 3


def test_the_log_of_two_chances_far_out():
    mp = pytest.importorskip("mpmath")
    rng = np.random.default_rng(1)

    def log_chance(z):
        return mp.log(mp.erfc(-z / mp.sqrt(2)) / 2)

    with mp.workdps(60):
        for _ in range(300):
            z = -(10 ** rng.uniform(1.6, 8))
            by = 10 ** rng.uniform(-12, 3) * (1 if rng.random() < 0.5 else -1)
            by = by if z - by < -20 else -by
            want = log_chance(mp.mpf(z)) - log_chance(mp.mpf(z) - mp.mpf(by))
            assert log_ndtr_apart(z, by) == pytest.approx(
                float(want), rel=1e-12
            )


def test_the_log_of_the_ratio_far_out():
    z = -np.array([5.0, 140.0, 1e4, 1e9])
    np.testing.assert_allclose(log_ratio(z), np.log(ratio_raw(z)), rtol=1e-13)
    assert log_ratio(-1e300) == pytest.approx(np.log(1e300))


def test_who_has_formulas():
    class Mine(type(sp.Normal)):
        pass

    data, ways = rows(0), np.ones(len(rows(0).x_tl), dtype=int)
    for name in ("Gamma_", ""):
        assert far.ll_far_out(data, ways, name, (1.0, 1.0), 0.0, 1.0) is None
        assert far.far_out(name, (1.0, 1.0), 1) is None
    # (a law of one's own can have any chance beyond an age)
    from surpyval.univariate.parametric.fitters.concave import family_of

    assert family_of(Mine("Normal")) == ""


@pytest.mark.parametrize("name", LAWS)
def test_what_is_no_law_has_no_value(name):
    """A search that overshoots to an edge of the parameters has to see it: a
    finite number there held it on a level part of the likelihood."""
    data, ways = rows(0), np.ones(len(rows(0).x_tl), dtype=int)
    first, second = LAWS[name][0]
    outside = [(first, 0.0), (first, -1.0), (first, INF), (first, np.nan)]
    outside += [(INF, second), (np.nan, second)]
    if name in ("Weibull", "LogLogistic"):
        outside += [(0.0, second), (-1.0, second)]
    for params in outside:
        given = (data, ways, f"{name}_", params, 0.0, 1.0)
        assert far.ll_far_out(*given) is None


def test_a_bound_from_a_level_start():
    model = sp.LogLogistic.fit(
        [1.48, 0.282, 0.0525, 4.22], c=[1, 0, 1, 1], tl=0.042, tr=4.845125
    )
    # (by the profile in 80 digits the deviance is 3.8415 there)
    end = model.param_cb("beta", method="lr")[1]
    assert end == pytest.approx(2.359689, rel=1e-5)


@pytest.mark.parametrize("then", ["ends", "stays high", "is short"])
def test_a_walk_goes_on_past_a_crossing_that_is_none(monkeypatch, then):
    """A profile that the searches overstate up to a crossing, and solve a
    hair past it, as they did on some processors (``past_a_false_crossing``):
    the side was left open there, for its end further out."""
    x = [1.1, 1.9, 2.4, 3.3, 3.9, 5.2, 7.0, 11.0]
    model = sp.LogLogistic.fit(x, tl=0.5)
    hat = float(model.params[1])
    end = model.param_cb("beta", method="lr")[1]
    crit = chi2.ppf(0.95, 1)

    searches = type(model._lr_searches())
    solve = searches._profile_neg_ll
    false = float(np.sqrt(hat * end))
    at_false = solve(model._lr_searches(), 1, false)
    short = crit - 2.0 * (at_false - model.neg_ll())
    assert 1.0 < short < crit
    lower = []

    def overstated(self, idx, value, *args, **kwargs):
        nll = solve(self, idx, value, *args, **kwargs)
        past = float(np.log(value / false))
        if idx != 1 or value <= hat:
            return nll
        if value > 50 * hat:
            # (the profile far out is not solved either, as there)
            return np.nan
        if 3e-7 < past < 3e-6:
            lower.append(value)
            return nll
        if lower and then != "stays high":
            return nll
        share = np.log(value / hat) / np.log(false / hat)
        return nll + 0.5 * short * share

    monkeypatch.setattr(searches, "_profile_neg_ll", overstated)
    if then == "is short":
        # (the check after the search finds values beyond the next crossing)
        monkeypatch.setattr(
            engine, "parameter_side_reason", lambda *args: "witness"
        )
    again = sp.LogLogistic.fit(x, tl=0.5)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        found = again.param_cb("beta", method="lr")[1]
    assert lower
    if then != "ends":
        # No crossing that stands: open, as it was, and said
        assert found == np.inf
        assert any("upper" in str(w.message) for w in said)
    else:
        assert found == pytest.approx(end, rel=1e-7) and not said


def test_a_bound_far_out_is_the_same(monkeypatch):
    x = [130000.0, 169000.0, 155000.0, 134000.0, 155000.0]
    model = sp.Normal.fit(x, tr=174850.0)
    found = model.cb([155000.0], method="lr")
    # (0.36 has these)
    np.testing.assert_allclose(found, [[0.0971194320, 1.0]], rtol=1e-8)
