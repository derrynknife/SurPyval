"""The bounds of a survival curve with weights ``w`` where one unit has most
of the weight at risk, or a time leaves nobody at risk (#2509;
``docs/proofs/aalen_weights.rst``, "Survival curves with weights").

The variances are held against the formulas of the page, summed unit by unit
and time by time here (tolerance: rounding, 1e-10), and what must not change
against the influences alone, to the last bit."""

import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import surpyval as sp
from surpyval.univariate.competing_risks.aalen_johansen import (
    weighted_aalen_johansen,
)
from surpyval.univariate.nonparametric import _weighted

FITTERS = ("KaplanMeier", "NelsonAalen", "FlemingHarrington")
HOW = {
    "KaplanMeier": "Kaplan-Meier",
    "NelsonAalen": "Nelson-Aalen",
    "FlemingHarrington": "Fleming-Harrington",
}


def _fit(name, *args, **kwargs):
    with warnings.catch_warnings():
        # (few units, which the fits say)
        warnings.simplefilter("ignore")
        return getattr(sp, name).fit(*args, **kwargs)


def _sample(seed, n=14, ties=False, late=False):
    rng = np.random.default_rng(seed)
    x = rng.exponential(1, n)
    x = np.ceil(4 * x) if ties else x
    c = (rng.random(n) < 0.2).astype(int)
    w = np.exp(rng.normal(0, 1.2, n))
    tl = np.where(rng.random(n) < 0.4, x * rng.random(n), 0.0)
    return x, c, w, tl if late else np.zeros(n)


def _by_hand(name, x, c, w, tl):
    """The variance of ``log S`` at each failure time and the times: the
    formulas of the page, a unit and a time at once."""
    n = len(x)
    U, counted, out = np.zeros(n), 0.0, []
    times = np.unique(x)
    for s in times:
        at_risk = (tl < s) & (x >= s)
        fails = at_risk & (x == s) & (c == 0)
        m = fails.sum()
        if m:
            r, d = w[at_risk].sum(), w[fails].sum()
            nobody = m == at_risk.sum()
            aside = fails & ((w / r > 0.5 + 1e-9) | nobody)
            kept = fails & ~aside
            share = 0.0 if not kept.any() else w[kept].sum() / d
            if name == "KaplanMeier":
                counted += np.inf if nobody else 0.0
                each = 0.0 if nobody else 1 / (r * (r - d))
                own, all_ = 0.0 if nobody else 1 / (r - d), each * d
            elif name == "NelsonAalen":
                each, own, all_ = 1 / r**2, 1 / r, d / r**2
            else:
                a = d / m
                den = r - np.arange(m) * a
                each = np.mean(1 / den**2)
                own = np.sum(r / den**2) / m
                all_ = np.sum(a / den**2)
            counted += np.sum(w[aside] ** 2) * each
            U += -own * kept + all_ * share * at_risk
        out.append(np.sum(w**2 * U**2) + counted)
    return times, np.array(out)


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("name", FITTERS)
def test_the_variance_is_that_of_the_page(name, ties, late):
    seen = 0
    for seed in range(12):
        x, c, w, tl = _sample(seed, ties=ties, late=late)
        model = _fit(name, x, c, w=w, tl=tl)
        times, var = _by_hand(name, x, c, w, tl)
        assert_array_equal(model.x, times)
        assert_allclose(model.greenwood, var, rtol=1e-10)
        seen += _ladder(x, c, w, tl).aside.sum()
    assert seen > 12


def _ladder(x, c, w, tl, n=None):
    t = np.column_stack([tl, np.full(len(x), np.inf)])
    return _weighted.WeightedLadder(
        x, c, np.ones(len(x)) if n is None else n, t, w
    )


@pytest.mark.parametrize("name", FITTERS)
def test_only_the_bounds_from_the_first_such_failure_on_change(
    name, monkeypatch
):
    for seed in range(12):
        x, c, w, tl = _sample(seed, n=30, late=seed % 2 == 1)
        ladder = _ladder(x, c, w, tl)
        first = ladder.exit[ladder.aside].min()
        new = _fit(name, x, c, w=w, tl=tl)
        with monkeypatch.context() as m:
            m.setattr(_weighted, "OWN_SAY", np.inf)
            old = _fit(name, x, c, w=w, tl=tl)
        assert_array_equal(new.R, old.R)
        assert_array_equal(new.greenwood[:first], old.greenwood[:first])
        assert new.greenwood[first] > old.greenwood[first] or (
            np.isinf(new.greenwood[first]) and np.isinf(old.greenwood[first])
        )


@pytest.mark.parametrize("name", FITTERS)
def test_no_failure_set_aside_no_change(name, monkeypatch):
    # The last three units are withdrawn, and all weigh about the same
    rng = np.random.default_rng(5)
    x, w = np.sort(rng.exponential(1, 40)), rng.uniform(1, 1.4, 40)
    c = (np.arange(40) > 36).astype(int)
    new = _fit(name, x, c, w=w)
    monkeypatch.setattr(_weighted, "OWN_SAY", np.inf)
    assert_array_equal(new.greenwood, _fit(name, x, c, w=w).greenwood)


@pytest.mark.parametrize("name", FITTERS)
@pytest.mark.parametrize("ties", [False, True])
def test_scale_and_counts(name, ties):
    """The scale of the weights changes nothing, and a row that counts
    ``n`` units is ``n`` rows."""
    rng = np.random.default_rng(8)
    for seed in range(8):
        x, c, w, tl = _sample(seed, n=9, ties=ties, late=seed % 2 == 1)
        n = rng.integers(1, 3, 9)
        model = _fit(name, x, c, n=n, w=w, tl=tl)
        scaled = _fit(name, x, c, n=n, w=1e6 * w, tl=tl)
        rows = np.repeat(np.arange(9), n)
        copies = _fit(name, x[rows], c[rows], w=w[rows], tl=tl[rows])
        for other in (scaled, copies):
            assert_allclose(other.greenwood, model.greenwood, rtol=1e-9)
            assert_allclose(other.R, model.R, rtol=1e-9)


def test_the_curve_is_exactly_zero_where_nobody_is_left():
    """``r - d`` is rounding there, and gave nan, or 1e-17 with bounds of no
    width; without weights the survival is 0."""
    for seed in range(60):
        rng = np.random.default_rng(seed)
        x, w = rng.exponential(1, 50), np.exp(rng.normal(0, 0.7, 50))
        model = _fit("KaplanMeier", x, w=w)
        ages = np.sort(x)
        assert model.sf(ages[-1]) == 0.0 and model.ff(ages[-1]) == 1.0
        low, high = np.ravel(model.cb(ages[-1:]))
        assert low == 0.0
        # (the least of the upper bounds before)
        assert high == np.min(model.cb(ages[:-1])[:, 1]) > model.sf(ages[-2])


def test_late_entry_after_the_curve_has_reached_zero():
    x, tl, w = [1, 2, 5, 6], [0, 0, 3, 3], [0.7, 0.1, 0.2, 0.3]
    ages = [1, 2, 4, 5, 6]
    plain = _fit("KaplanMeier", x, tl=tl)
    model = _fit("KaplanMeier", x, tl=tl, w=w)
    assert_array_equal(plain.sf(ages)[1:], 0.0)
    assert_array_equal(model.sf(ages)[1:], 0.0)
    assert_allclose(model.sf(1), 0.125)


def test_a_worked_example():
    """Weights 1, 1, 6 and 2 at the ages 1 to 4: the unit of weight 6 has 6
    of the 8 at risk, and the last is alone."""
    x, w = [1, 2, 3, 4], np.array([1.0, 1, 6, 2])
    na = _fit("NelsonAalen", x, w=w).greenwood
    km = _fit("KaplanMeier", x, w=w).greenwood
    assert_allclose(na[2:] - na[1], [(6 / 8) ** 2, (6 / 8) ** 2 + 1])
    assert_allclose(km[2] - km[1], 36 / (8 * 2))
    assert km[3] == np.inf


@pytest.mark.parametrize("name", FITTERS)
def test_what_is_made_of_the_variance_takes_it(name):
    """The restricted mean, and the survival given survival to an age. The
    fifth unit of eight has 20 of the 23.5 at risk."""
    x, c = np.arange(1.0, 9.0), np.array([0, 0, 1, 0, 0, 0, 0, 0])
    w = np.array([1, 2, 1, 3, 20, 1, 2, 0.5])
    ladder = _ladder(x, c, w, np.zeros(8))
    model = _fit(name, x, c, w=w)
    how, tau = HOW[name], float(np.max(x))
    ages = x[[1, 3, 4, 6]]
    # Given survival to 0 the bounds are cb's
    assert_allclose(model.cs_cb(ages, 0.0), model.cb(ages), rtol=1e-9)
    # Given survival past it, the fifth unit's failure is not counted
    given, first = model._window_curve(5.0, ladder)[1], ladder.exit[4]
    assert_array_equal(given[: first + 1], 0.0)
    assert given[first + 1] < 0.5 * model.greenwood[first + 1]
    # What a failure set aside adds to the variance of the area is its own
    # term times the square of the area after it
    R = np.exp(np.cumsum(ladder.log_sf_increments(how)))
    counted = ladder._count_variance(how)
    late = np.append(np.diff(ladder.x), 0.0) * R
    A = np.cumsum(late[::-1])[::-1]
    more = np.sum(counted[A > 0] * A[A > 0] ** 2)
    assert more > 0
    total = ladder.area_variance(how, R, tau)
    ladder._count_variance = lambda how: np.zeros(ladder.x.size)
    assert_allclose(total - ladder.area_variance(how, R, tau), more)
    assert_allclose(model.rmst(tau)["se"] ** 2, total)


def test_incidences_by_hand():
    """Ages 1 to 5, the weights 1, 2, 9, 1, 2 and the causes a, b, a, b, a:
    the third unit has 9 of the 12 at risk, and the last is alone. What these
    two add is written out."""
    x, w = np.arange(1.0, 6.0), np.array([1.0, 2, 9, 1, 2])
    c, cause = np.zeros(5, dtype=int), np.array([0, 1, 0, 1, 0])
    ones = np.ones(5)
    _, r, d, d_e, var = weighted_aalen_johansen(x, c, ones, w, cause, 2)
    S = np.cumprod(1 - d / r)
    S_prev = np.append(1.0, S[:-1])
    F = np.cumsum(S_prev * d_e / r, axis=1)
    j = 2
    after = (F[:, j:] - F[:, [j]]) / S[j]
    big = (S_prev[j] * 9 / 12) ** 2 * (np.array([[1.0], [0]]) - after) ** 2
    alone = S_prev[4] ** 2 * np.array([1.0, 0.0])
    # The influences: failures 1, 2 and 4 alone
    U, V = np.zeros((2, 5)), np.zeros(5)
    kept = []
    for k in range(5):
        h = d_e[:, k] / r[k]
        at_risk = np.arange(5) >= k
        own = (np.arange(5) == k) & (k not in (2, 4))
        h_own = h if k not in (2, 4) else 0 * h
        jumps = np.array([own & (cause == e) for e in (0, 1)])
        U = U + S_prev[k] * (
            (jumps - at_risk * h_own[:, None]) / r[k] + h[:, None] * V
        )
        if k not in (2, 4):
            V = V - (own - at_risk * d[k] / r[k]) / (r[k] - d[k])
        kept.append(np.sum(w**2 * U**2, axis=1))
    expected = np.array(kept).T
    expected[:, j:] += big
    expected[:, 4] += alone
    assert_allclose(var, expected, rtol=1e-10, atol=1e-14)


def test_incidences_before_the_first_such_failure_are_as_they_were(
    monkeypatch,
):
    rng = np.random.default_rng(4)
    n = 40
    x, w = rng.exponential(1, n), np.exp(rng.normal(0, 1, n))
    e = np.where(rng.random(n) < 0.5, "a", "b").astype(object)
    c = (rng.random(n) < 0.2).astype(int)
    e[c == 1] = None
    ladder = _ladder(x, c, w, np.zeros(n))
    first = ladder.exit[ladder.aside].min()
    new = sp.CompetingRisks.fit(x, e, c, w=w)
    monkeypatch.setattr(_weighted, "OWN_SAY", np.inf)
    old = sp.CompetingRisks.fit(x, e, c, w=w)
    assert_array_equal(new.CIF, old.CIF)
    assert_array_equal(new.cif_var[:, :first], old.cif_var[:, :first])
    assert np.all(new.cif_var[:, -1] >= old.cif_var[:, -1])
    assert np.any(new.cif_var[:, -1] > 1.01 * old.cif_var[:, -1])


@pytest.mark.parametrize(
    "name, last", [("KaplanMeier", -2), ("NelsonAalen", -1)]
)
def test_the_bounds_hold_the_truth_at_late_ages(name, last):
    """The simulation of #2509, its seed and size: 0.81 (Kaplan-Meier at the
    last failure but one) and 0.70 (Nelson-Aalen at the last) of the 95%
    bounds held the true value. The Monte Carlo error is 0.011."""
    rng = np.random.default_rng(3)
    held = 0
    for _ in range(400):
        x = rng.exponential(1, 50)
        w = np.exp(rng.normal(0, 0.7, 50))
        age = np.sort(x)[last]
        low, high = np.ravel(_fit(name, x, w=w).cb([age], on="sf"))
        held += low <= np.exp(-age) <= high
    assert held / 400 > 0.90
