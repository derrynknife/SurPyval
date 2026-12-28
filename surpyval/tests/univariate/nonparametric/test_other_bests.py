"""Whether a truncated Turnbull estimate is the only most likely curve
(``_other_bests``), against a search for a direction in which the likelihood
is level, by a linear programme that knows nothing of the rule."""

import warnings
from fractions import Fraction

import numpy as np
import pytest
from scipy.optimize import linprog

import surpyval as sp
from surpyval.univariate.nonparametric._npmle_proof import Rows
from surpyval.univariate.nonparametric._other_bests import (
    _by_the_steps,
    _joined_for_good,
    falls_apart,
    on_held_pieces,
    only_one,
)
from surpyval.univariate.nonparametric._turnbull_npmle import npmle_existence

INF = np.inf
KM = dict(turnbull_estimator="Kaplan-Meier")
#: Three units failed after 2 and by 4, of those running at 1 and watched to 4;
#: four by 1, of those that failed by 3
TWO = dict(xl=[2, 0], xr=[4, 1], c=[2, 2], n=[3, 4], tl=[1, 0], tr=[4, 3])


def _sums(rows, p):
    """Each row's mass in its support and in its window."""
    return (
        np.array([p[a : b + 1].sum() for a, b in zip(rows.lo, rows.hi)]),
        np.array([p[a : b + 1].sum() for a, b in zip(rows.wl, rows.wh)]),
    )


def _level(rows, p):
    """The largest step that keeps every ratio of the masses ``p``."""
    at = np.arange(rows.K)
    S = (rows.lo[:, None] <= at) & (at <= rows.hi[:, None])
    W = (rows.wl[:, None] <= at) & (at <= rows.wh[:, None])
    s, w = _sums(rows, p)
    fixed = np.vstack([S / s[:, None] - W / w[:, None], np.ones(rows.K)])
    bounds = [(0.0 if each <= 1e-7 else -1.0, 1.0) for each in p]
    best = np.zeros(rows.K)
    for k in at:
        for sign in (1.0, -1.0):
            goal = np.zeros(rows.K)
            goal[k] = sign
            found = linprog(
                goal, A_eq=fixed, b_eq=np.zeros(len(fixed)), bounds=bounds
            )
            if found.success and -found.fun > np.max(np.abs(best)):
                best = found.x
    return best


def _likelihood(rows, p):
    s, w = _sums(rows, p)
    return float(rows.n @ (np.log(s) - np.log(w)))


def _together(rows):
    """Numbers of the pieces, the same for those that the same rows hold, of
    the rows that say something."""
    says = (rows.lo > rows.wl) | (rows.hi < rows.wh)
    at = np.arange(rows.K)
    held = [
        (a <= at) & (at <= b)
        for lo, hi in ((rows.lo, rows.hi), (rows.wl, rows.wh))
        for a, b in zip(lo[says], hi[says])
    ]
    if not held:
        return np.zeros(rows.K, dtype=int)
    which = np.unique(np.array(held), axis=1, return_inverse=True)[1]
    return which.reshape(-1)


def _samples(seed, many, K, m, kind):
    """Small data on ``K`` periods, the fit, its rows and its masses."""
    rng = np.random.default_rng([32, seed])
    for _ in range(many):
        wl, a, b, wh = np.sort(rng.integers(0, K, (m, 4)), axis=1).T
        if kind == "late":
            wh = np.full(m, K - 1)
        n = rng.integers(1, 5, m)
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            model = sp.Turnbull.fit(
                xl=a, xr=b + 1, c=[2] * m, n=n, tl=wl, tr=wh + 1, **KM
            )
        rows = on_held_pieces(a, b, wl, wh, n, K)
        held = np.zeros(K, dtype=bool)
        for first, last in zip(a, b):
            held[first : last + 1] = True
        curve = np.append(1.0, model.sf(np.arange(1.0, K + 1)))
        yield model, rows, -np.diff(curve)[held], said


@pytest.mark.parametrize("estimator", ["Kaplan-Meier", "Fleming-Harrington"])
def test_two_groups_that_nothing_compares(estimator):
    with pytest.warns(UserWarning, match="is not unique") as said:
        model = sp.Turnbull.fit(**TWO, turnbull_estimator=estimator)
    assert len(said) == 1 and "nothing compares" in str(said[0].message)
    assert model.npmle == "not unique"
    if estimator == "Kaplan-Meier":
        assert model.maximum == "verified" and model.maximum_exists
        assert "it is not the only one" in model.maximum_check().why


@pytest.mark.parametrize(
    "by_1", [Fraction(1, 9), Fraction(1, 2), 1 - Fraction(1, 7)]
)
def test_any_share_by_1_is_certain(by_1):
    """In fractions: with nothing between 1 and 3 each of the units above has
    a chance of 1."""
    mass = [by_1, Fraction(0), Fraction(0), 1 - by_1]
    assert sum(mass[2:4]) / sum(mass[1:4]) == 1
    assert sum(mass[0:1]) / sum(mass[0:3]) == 1


@pytest.mark.parametrize(
    "seed, many, K, m, kind",
    [(0, 500, 4, 4, "any"), (1, 250, 4, 4, "late"), (2, 150, 5, 7, "any")],
)
def test_what_is_said_of_others_is_so(seed, many, K, m, kind):
    apart = only = 0
    for model, rows, p, said in _samples(seed, many, K, m, kind):
        if model.npmle not in ("exists", "not unique"):
            continue
        s, w = _sums(rows, p)
        if np.any(w <= 1e-6):
            # (a curve that gives a window no chance; see the silent rows)
            continue
        if falls_apart(rows):
            apart += 1
            assert model.npmle == "not unique" and said
            step = _level(rows, p)
            assert np.max(np.abs(step)) > 1e-5
            # (half of the way to where some mass is used up)
            falls = step < -1e-9
            other = p + 0.5 * step * np.min(p[falls] / -step[falls])
            assert np.all(other > -1e-7)
            assert _likelihood(rows, other) == pytest.approx(
                _likelihood(rows, p), abs=1e-6
            )
        if model.npmle == "exists" and only_one(rows):
            only += 1
            # (but for where in an interval the mass is)
            step = np.bincount(_together(rows), _level(rows, p))
            assert np.max(np.abs(step)) < 1e-5
    # (the rule that shows it to be the only one is for windows open on one
    # side, which few of the others are)
    assert only > (40 if kind == "late" else 10) and (apart > 5 or seed)


def _lives(seed, units):
    """Units entered late, some watched to an age only, some inspected."""
    rng = np.random.default_rng([33, seed])
    a, entry = 10 * rng.weibull(1.5, 4 * units), rng.uniform(0, 8, 4 * units)
    entry[rng.random(4 * units) < 0.4] = -INF
    end = np.maximum(entry, 0) + rng.uniform(4, 15, 4 * units)
    end[rng.random(4 * units) < 0.5] = INF
    seen = np.flatnonzero((entry < a) & (a <= end))[:units]
    a, entry, end = a[seen], entry[seen], end[seen]
    ranged = rng.random(len(a)) < 0.5
    low = np.where(ranged, np.maximum(np.floor(a), entry), a)
    high = np.where(ranged, np.minimum(np.ceil(a), end), a)
    c = np.where(ranged, 2, 0)
    return dict(x=np.c_[low, high], c=c, tl=entry, tr=end)


@pytest.mark.filterwarnings("ignore")
def test_ordinary_data_are_not_warned_of():
    for seed in range(40):
        assert sp.Turnbull.fit(**_lives(seed, 25), **KM).npmle != "not unique"


def test_what_maximum_check_says_of_others():
    """Theorem 5; Theorem 26, whose three units have many best curves when
    each is there once, and one when the second is there twice."""
    other = "another curve is as likely"
    why = sp.Turnbull.fit([[1, 3], [2, 5]], **KM).maximum_check().why
    assert "no other is as likely" in why
    data = dict(x=[[0, 2], [1, 3], [2, 3]], c=[2] * 3, tl=[0, 0, 1], tr=3)
    why = sp.Turnbull.fit(**data, **KM).maximum_check().why
    assert other in why
    why = sp.Turnbull.fit(**data, n=[1, 2, 1], **KM).maximum_check().why
    assert other in why or "no other is as likely" in why
    late = sp.Turnbull.fit([3, 5, 6], tl=[0, 2, 3], **KM)
    assert "no other is as likely" in late.maximum_check().why


def test_a_large_sample_is_looked_at_when_it_is_asked():
    """Two groups as above, and many ages at which some units were seen."""
    ages = np.arange(80)
    lo = np.concatenate([[0], np.full(80, 90) + ages % 40])
    hi = np.concatenate([[0], np.full(80, 131) + ages % 60])
    wl = np.concatenate([[0], 1 + ages % 37])
    wh = np.concatenate([[89], np.full(80, 199)])
    rows = Rows(lo, hi, wl, wh, np.ones(81), 200)
    rows = on_held_pieces(*rows)
    assert falls_apart(rows, most=1e4) is None
    assert falls_apart(rows, most=1e9) in (True, False)


def test_the_check_says_what_the_fit_does():
    """All of the rows leave open whether there is a best curve, and those that
    say something tell the fit, and so the check, that there are more."""
    with pytest.warns(UserWarning, match="is not unique"):
        model = sp.Turnbull.fit(
            xl=[0, 2, 2, 0],
            xr=[1, 4, 4, 2],
            c=[2] * 4,
            n=[2, 4, 2, 4],
            tl=[0, 2, 1, 0],
            tr=[3, 4, 4, 2],
            **KM,
        )
    assert model.npmle == "not unique" and model.maximum == "verified"
    restored = sp.from_dict(model.to_dict(with_data=True))
    for each in (model, restored):
        assert "it is not the only one" in each.maximum_check().why


@pytest.mark.parametrize("seed", range(3))
def test_the_quick_look_never_hides_what_the_steps_show(seed):
    """A failure's own row can be left out, and its piece for one alike, as in
    the first of these; the look holds all the same."""
    rows = Rows(
        *np.array([[1, 1, 1, 2], [0, 2, 0, 3], [3, 3, 0, 3]]).T, np.ones(3), 4
    )
    assert _joined_for_good(rows) and not _by_the_steps(rows)
    rng = np.random.default_rng([34, seed])
    looked = 0
    for _ in range(1500):
        K, m = int(rng.integers(3, 7)), int(rng.integers(3, 9))
        wl, a, b, wh = np.sort(rng.integers(0, K, (m, 4)), axis=1).T
        exact = rng.random(m) < 0.5
        rows = on_held_pieces(a, np.where(exact, a, b), wl, wh, np.ones(m), K)
        if npmle_existence(*rows)[0] in ("does not exist", "undetermined"):
            continue
        if _joined_for_good(rows):
            looked += 1
            assert not _by_the_steps(rows)
    assert looked > 100
