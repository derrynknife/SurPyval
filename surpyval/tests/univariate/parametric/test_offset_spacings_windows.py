"""A Weibull with an offset by product of spacings, of units seen through
windows (``fitters.offset_spacings_windows``, Theorem 6a of
``docs/proofs/direct_moments_and_spacings.rst``): the product against one
worked out from the definition, no search higher than a fit that is proven,
and what is said where there is no best one."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

import surpyval as sp
from surpyval.univariate.parametric.fitters import (
    offset_spacings_windows as offsets,
)
from surpyval.univariate.parametric.fitters.spacings_in_a_window import (
    log_product,
    measured,
)

INF = np.inf
SHAPES = "all offset Weibulls with a shape (beta) of 1 or more"

#: Data whose best Weibull with a shape of 1 or more is inside
SETTLED = {
    "late entry": dict(x=[12, 13, 15, 16, 17, 19, 21, 24, 28], tl=10),
    "an end": dict(x=[11, 12, 13, 14, 16, 18, 21], tr=30),
    "ends of their own": dict(
        x=[12, 15, 17, 18, 19, 20, 21, 22, 23, 25],
        tr=[20, 30, 32, 31, 34, 29, 35, 33, 37, 40],
    ),
    "a range and one running": dict(
        x=[12, 16, 17, [17, 20], 20, 21, 22, 24, 25, 27, 29],
        c=[0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 1],
        tl=10,
    ),
    "inspections": dict(
        x=[[20, 22], [22, 24], [24, 26], [26, 28], [28, 30], [30, 32]],
        n=[3, 8, 9, 6, 3, 1],
        tl=18,
    ),
}


def split(data):
    return {"x": data.x, "c": data.c, "n": data.n, "t": data.t}


def spaced(**data):
    return measured(sp.Weibull, split(sp.SurpyvalData(**data)), True)


def by_definition(ages, windows, gamma, alpha, beta):
    """The log product of spacings of failures, some tied: the chance of each
    gap in the window of the unit there that came first (the latest end among
    those), a density for every other, and the gap after the last."""

    def hazard(age):
        return (max(age - gamma, 0.0) / alpha) ** beta

    def log_chance(start, end):
        """Of failure between two ages, given life to the first."""
        return np.log(-np.expm1(hazard(start) - hazard(end)))

    def log_density(age):
        u = (age - gamma) / alpha
        return np.log(beta / alpha) + (beta - 1) * np.log(u) - hazard(age)

    def log_gap(start, end, window):
        # (the life to the start of the window leaves both)
        low, high = window
        late = hazard(low) - hazard(start)
        return late + log_chance(start, end) - log_chance(low, high)

    total, before = 0.0, -INF
    for age in sorted(set(ages)):
        there = [w for a, w in zip(ages, windows) if a == age]
        there.sort(key=lambda w: (w[0], -w[1]))
        first, *others = there
        total += log_gap(max(before, first[0]), age, first)
        for low, high in others:
            total += log_density(age) + hazard(low) - log_chance(low, high)
        before = age
    if before < first[1]:
        total += log_gap(before, first[1], first)
    return total


@pytest.mark.parametrize("seed", range(6))
def test_the_product_is_that_of_the_definition(seed):
    """Part 1, with a window for each unit, ties, and the offset before, in
    and after the starts."""
    rng = np.random.default_rng(seed)
    ages = np.round(rng.uniform(5, 15, 9))
    low = np.where(rng.random(9) < 0.7, ages - rng.uniform(0.5, 4, 9), -INF)
    high = np.where(rng.random(9) < 0.7, ages + rng.uniform(0.5, 9, 9), INF)
    seen = spaced(x=ages, tl=low, tr=high)
    for _ in range(5):
        gamma = ages.min() - rng.uniform(0.1, 6)
        alpha, beta = rng.uniform(2, 12), rng.uniform(0.5, 4)
        found = log_product(sp.Weibull, seen.rows, [alpha, beta], gamma)
        known = by_definition(ages, list(zip(low, high)), gamma, alpha, beta)
        np.testing.assert_allclose(found, known, rtol=1e-9)
        # (what the search goes by)
        mean = seen.objective(sp.Weibull, [alpha, beta], gamma)
        np.testing.assert_allclose(-9 * mean, known, rtol=1e-9)


@pytest.mark.parametrize("name", SETTLED)
def test_a_fit_is_proven_and_no_search_is_higher(name):
    data = SETTLED[name]
    model = sp.Weibull.fit(**data, how="MPS", offset=True)
    check = model.maximum_check()
    assert (check.status, check.region) == ("proven", SHAPES)
    assert 0 <= check.gap <= 1e-6
    assert "Theorem 6a" in check.theorem and "11h" in check.theorem
    assert "product of spacings is the likelihood" in check.why

    seen = spaced(**data)
    known = np.asarray(sp.SurpyvalData(**data).x, dtype=float)
    first = np.min(known if known.ndim == 1 else known[:, 1])

    def level(p):
        if not -50 < p[1] < 50:
            return 1e6
        gamma, beta = first - np.exp(p[0]), 1 + np.exp(p[2])
        value = log_product(sp.Weibull, seen.rows, [np.exp(p[1]), beta], gamma)
        return -value if np.isfinite(value) else 1e6

    own = log_product(sp.Weibull, seen.rows, model.params, model.gamma)
    rng = np.random.default_rng(1)
    for _ in range(6):
        start = [rng.uniform(-1, 4), rng.uniform(1, 4), rng.uniform(-2, 2)]
        found = minimize(level, start, method="Nelder-Mead")
        assert -found.fun <= own + check.gap + 1e-9


@pytest.mark.parametrize(
    "window",
    [
        dict(tl=10),
        dict(tr=30),
        dict(tl=10, tr=30),
        dict(tl=[10, 11, 10, 3, 4, 5]),
    ],
)
def test_a_tied_first_failure_has_no_best_offset(window):
    """Part 3: it ended "MPS FAILED" in windows."""
    x = [12, 12, 15, 17, 21, 24]
    with pytest.warns(UserWarning, match="No finite maximum") as said:
        model = sp.Weibull.fit(x, **window, how="MPS", offset=True)
    assert len(said) == 1
    assert "the first failure (12)" in str(said[0].message)
    assert "fixed={'gamma': value}" in str(said[0].message)
    assert model.maximum_exists is False
    check = model.maximum_check()
    assert check.status == "none" and "Theorem 6a" in check.theorem
    # the product as the offset closes on the failures, by the definition
    low = np.broadcast_to(window.get("tl", -INF), 6)
    high = np.broadcast_to(window.get("tr", INF), 6)
    windows = list(zip(low, high))
    near = [
        by_definition(x, windows, 12 - 10.0**-k, 8.0, 0.1)
        for k in (2, 6, 10, 14)
    ]
    assert np.all(np.diff(near) > 5)


def test_a_tie_with_one_known_to_have_failed_before_it_can_have_a_best():
    """The chance of the one found failed falls to 0 as the offset closes on
    the tie."""
    data = dict(x=[11, 13, 13, 15, 17, 21, 24], c=[-1, 0, 0, 0, 0, 0, 0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.Weibull.fit(**data, tl=8, how="MPS", offset=True)
    assert model.maximum_exists is not False


def test_a_window_that_ends_before_the_tie_holds_the_offset_back():
    """A unit still running at 1 in a window up to 1.5 failed by then, and a
    law that starts near the tie at 2 gives it no chance."""
    data = dict(x=[1, 2, 2, 3, 4, 5], c=[1, 0, 0, 0, 0, 0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.Weibull.fit(
            **data, tr=[1.5] + [INF] * 5, how="MPS", offset=True
        )
        other = sp.Weibull.fit(
            **data, tr=[2.5] + [INF] * 5, how="MPS", offset=True
        )
    assert model.maximum_exists is not False
    assert model.gamma < 1.5
    assert model.maximum_check().status != "none"
    assert other.maximum_exists is False


#: A unit that was seen only if it failed by 3, and did at that very age: its
#: gap is its whole window, which says nothing but where the offset can be
FIRST_BY_3 = dict(
    x=[3, 12, 13, 15, 16, 17, 19, 21, 24, 28],
    tl=[1] + [10] * 9,
    tr=[3] + [INF] * 9,
)


def test_a_gap_that_fills_its_window_holds_the_offset_back():
    """A window that only one law in the limit fits is not forgotten with the
    row that is left out: 10.386 was called a better offset than the fit's."""
    model = sp.Weibull.fit(**FIRST_BY_3, how="MPS", offset=True)
    check = model.maximum_check()
    assert model.gamma < 3
    assert check.status == "not known"
    assert "the end of the window of a unit" in check.why


def test_a_tie_that_a_filled_window_comes_before_can_have_a_best():
    """Two failed at 5, the last age that they could be seen at, and one at
    4.8 of a window that ends then. An offset could not come to 5, so the tie
    lifts nothing: no best was claimed on these."""
    x = [4.8, 5, 5, 5.1, 7.5, 9, 10, 10.9, 11.6, 12.3, 13, 13.8, 15]
    tl, tr = [1, 4.9, 4.9] + [-INF] * 10, [4.8, 5, 5] + [INF] * 10
    model = sp.Weibull.fit(x, tl=tl, tr=tr, how="MPS", offset=True)
    check = model.maximum_check()
    assert (check.status, check.region) == ("proven", SHAPES)
    windows = list(zip(tl, tr))
    own = by_definition(x, windows, model.gamma, *model.params)
    assert own == pytest.approx(-27.15446, abs=1e-5)

    def level(p):
        gamma, beta = 4.8 - np.exp(p[0]), 1 + np.exp(p[2])
        with np.errstate(all="ignore"):
            value = by_definition(x, windows, gamma, np.exp(p[1]), beta)
        return -value if np.isfinite(value) else 1e6

    rng = np.random.default_rng(3)
    for _ in range(6):
        start = [rng.uniform(-1, 3), rng.uniform(1, 3), rng.uniform(-2, 2)]
        found = minimize(level, start, method="Nelder-Mead")
        assert -found.fun <= own + check.gap + 1e-7


def test_a_higher_peak_than_the_search_found_is_taken():
    """The search ended at a shape of 0.505, in silence, at a log product of
    -22.856; one of 0.657 has -22.327."""
    x = [27.467, 14.63, 12.119, 8.604, 12.486, 9.223, 25.079, 9.529]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.Weibull.fit(x, tl=7, how="MPS", offset=True)
    windows = [(7.0, INF)] * len(x)
    level = by_definition(x, windows, model.gamma, *model.params)
    assert level > -22.33
    for shape in (1.0, 1.1, 1.3):
        for gamma in (-5.0, 2.0, 6.0, 8.0):
            for alpha in (3.0, 8.0, 15.0):
                other = by_definition(x, windows, gamma, alpha, shape)
                assert other < level
    # of shapes below 1 nothing is known
    assert model.maximum_check().status == "not known"


@pytest.mark.parametrize(
    "data, limit",
    [
        (dict(x=[3, 5, 8, 9, 14], tl=2), "a Gumbel"),
        (
            dict(
                x=[10.21, 15.968, 14.409, 16.383, 13.223, 15.036, 16.576]
                + [11.311],
                tr=17,
            ),
            "as a power of the age",
        ),
    ],
)
def test_a_limit_that_is_better_than_all_is_named(data, limit):
    """Both ended far out in silence, or with another law named."""
    with pytest.warns(UserWarning, match="No finite maximum") as said:
        model = sp.Weibull.fit(**data, how="MPS", offset=True)
    assert len(said) == 1 and limit in str(said[0].message)
    assert model.maximum == "no finite maximum"
    assert ("surpyval.Gumbel" in str(said[0].message)) == ("Gumbel" in limit)
    # a law nearer the limit spaces the data better
    if "Gumbel" in limit:
        gumbel = sp.Gumbel.fit(**data, how="MPS")
        high = -gumbel.res.fun * len(data["x"])
        seen = spaced(**data)
        own = log_product(sp.Weibull, seen.rows, model.params, model.gamma)
        assert own <= high + 1e-6


def test_a_bootstrap_only_searches(monkeypatch):
    model = sp.Weibull.fit(**SETTLED["late entry"], how="MPS", offset=True)

    def never(*_):
        raise AssertionError("asked in a refit")

    monkeypatch.setattr(offsets, "best_in_windows", never)
    low, high = model.cb(20.0, method="bootstrap", n_boot=20, random_state=1)
    assert 0 <= low <= high <= 1


def test_what_is_not_looked_for():
    data = SETTLED["late entry"]
    held = sp.Weibull.fit(**data, how="MPS", fixed={"gamma": 5.0}, offset=True)
    other = sp.LogNormal.fit(**data, how="MPS", offset=True)
    for model in (held, other):
        assert model.maximum_check().status == "not known"
    assert not offsets.is_taken(sp.Weibull, spaced(x=[3, 5, 8, 9]))


def test_a_start_within_rounding_of_an_age_is_fitted():
    """The two come out as one age, and the cells next to it have no number.
    The fit had raised an error of the ranges: now nothing is said of these
    cells, and the fit warns that the best it found is not verified."""
    start = np.nextafter(8, 0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = sp.Weibull.fit(
            [3, 4, 5, 6.5, 8, 11],
            tl=[1, 1, 1, 1, start, 2],
            how="MPS",
            offset=True,
        )
    said = [str(w.message) for w in caught]
    assert len(said) == 1 and "did not reach a verified optimum" in said[0]
    assert np.all(np.isfinite([model.gamma, *model.params]))
    assert model.maximum_check().status == "not known"
