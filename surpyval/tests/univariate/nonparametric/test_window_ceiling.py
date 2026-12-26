"""The slower ceiling for censored units with windows closed on both sides
(``Turnbull`` with the Kaplan-Meier option, ``model.maximum_check()``)."""

from importlib import import_module

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.nonparametric import _npmle_proof as proof
from surpyval.univariate.nonparametric import _window_ceiling as ceiling
from surpyval.univariate.nonparametric._turnbull_npmle import npmle_existence
from surpyval.univariate.nonparametric._window_ceiling import (
    MOST_WINDOWS,
    Windows,
    window_ceiling,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN

turnbull = import_module("surpyval.univariate.nonparametric.turnbull")
KM = {"turnbull_estimator": "Kaplan-Meier"}


def _fitted(xl, xr, tl, tr, n=None):
    c = [2] * len(xl)
    return sp.Turnbull.fit(xl=xl, xr=xr, c=c, n=n, tl=tl, tr=tr, **KM)


def _block(rng):
    """Rows of one block, of the kind that no ceiling at the fit covers."""
    while True:
        K, m = int(rng.integers(3, 6)), int(rng.integers(3, 8))
        wl, lo, hi, wh = np.sort(rng.integers(0, K, (m, 4)), axis=1).T
        n = rng.integers(1, 10, m).astype(float)
        rows, _ = proof.simplify(proof.Rows(lo, hi, wl, wh, n, K))
        if not len(rows.n):
            continue
        b = proof.blocks(rows)
        if len(b.start) == 1 and not (b.left[0] or b.right[0] or b.exact[0]):
            return rows


def test_no_masses_in_a_box_are_above_its_ceiling():
    """Theorem 29, for any box and wherever the search is."""
    rng = np.random.default_rng(90)
    for _ in range(12):
        problem = Windows(_block(rng))
        near = rng.dirichlet(np.ones(problem.K))
        for _ in range(5):
            p = rng.dirichlet(np.full(problem.K, 0.7))
            w = problem.V @ p
            wide = rng.uniform(0.01, 1.5, len(w))
            low = np.where(rng.random(len(w)) < 0.3, 0.0, w * np.exp(-wide))
            top = np.minimum(w * np.exp(wide), 1.0)
            most, _ = problem.ceiling(low, top, near, -np.inf)
            assert problem.value(p) <= most + 1e-12


def test_where_every_window_can_be_empty_the_rows_add_nothing():
    """Theorem 29 with every row let go: each at its own best, or 0."""
    truncated = np.array([True, True, False, True])
    problem = Windows(
        proof.Rows(*(part[truncated] for part in PEAKS[:5]), PEAKS.K)
    )
    d, K = len(problem.N), problem.K
    at = np.full(K, 1 / K)
    most, _ = problem.ceiling(np.zeros(d), np.ones(d), at, -np.inf)
    assert problem.value(HIGHER) <= most <= 1e-9


def test_near_the_fit_nothing_is_above_the_second_order():
    """Theorem 30, against masses drawn in the box."""
    rng = np.random.default_rng(91)
    settled = 0
    for _ in range(12):
        problem = Windows(_block(rng))
        start = rng.dirichlet(np.ones(problem.K))
        p = problem.settled(problem.climb(start, 20000))
        w, floor = problem.V @ p, problem.value(p)
        for half in (0.3, 0.05):
            l, u = w * np.exp(-half), np.minimum(w * np.exp(half), 1.0)
            rise = problem.rise(l, u, p, floor)
            if rise is None:
                continue
            settled += 1
            for _ in range(200):
                other = rng.dirichlet(np.full(problem.K, 0.5))
                q = p + rng.random() ** 3 * (other - p)
                at = problem.V @ q
                if np.all((l <= at) & (at <= u)):
                    assert problem.value(q) <= floor + rise + 1e-10
    assert settled >= 6


def test_no_masses_are_above_the_ceiling():
    """Theorem 31, against the EM from other starts; and what has no best
    answer by the other theorems is not said to have one."""
    rng = np.random.default_rng(92)
    found = 0
    for _ in range(15):
        rows = _block(rng)
        problem = Windows(rows)
        answer = window_ceiling(rows, np.full(rows.K, 1 / rows.K), 2e6)
        if npmle_existence(*rows)[0] == "does not exist":
            assert not answer.exists
        if answer.top is None:
            continue
        found += 1
        assert answer.top <= problem.value(answer.p) + PROVEN_WITHIN
        for _ in range(4):
            p = problem.climb(rng.dirichlet(np.full(rows.K, 0.5)), 500)
            assert problem.value(p) <= answer.top + 1e-12
    assert found >= 10


@pytest.mark.filterwarnings("ignore")
def test_the_lower_of_two_peaks_is_beaten():
    """19 units (docs/proofs/nonparametric.rst, Theorem 16)."""
    inf = np.inf
    model = _fitted(
        [3] * 6 + [2] * 7 + [1] * 4 + [0] * 2,
        [4] * 13 + [3] * 4 + [2] * 2,
        [1] * 13 + [-inf] * 6,
        [4] * 13 + [inf] * 4 + [3] * 2,
    )
    np.testing.assert_allclose(model.R, [1, 0.75, 0.75, 0.5, 0], atol=1e-6)
    check = model.maximum_check()
    assert check.status == "beaten" and check.maximum_exists is True
    np.testing.assert_allclose(
        check.params, [1, 1, 28 / 36, 27 / 36, 0], atol=1e-5
    )
    best = 6 * np.log(3 / 4) + 7 * np.log(7 / 9) + 4 * np.log(1 / 4)
    best += 2 * np.log(8 / 9)
    fit = 6 * np.log(2 / 3) + 4 * np.log(1 / 4) + 2 * np.log(1 / 2)
    assert check.by == pytest.approx(best - fit, abs=1e-6)


@pytest.mark.filterwarnings("ignore")
def test_data_whose_counts_decide_are_shown_to_have_a_maximum():
    """Theorem 13 with v = 30."""
    model = _fitted(
        [0, 1, 0, 3], [1, 3, 1, 4], [0, 0, 0, 2], [4, 4, 2, 4], [1, 1, 30, 4]
    )
    assert (model.npmle, model.maximum_exists) == ("undetermined", None)
    check = model.maximum_check()
    assert check.status == "proven" and check.maximum_exists is True
    assert check.gap <= PROVEN_WITHIN


@pytest.mark.filterwarnings("ignore")
def test_a_study_of_three_cohorts_is_proven():
    rng = np.random.default_rng(1)
    units, visits = 60, np.array([0, 3, 6, 9, 11, 14, 18, 21, 25.0])
    x = rng.weibull(1.5, 6 * units) * 10
    cohort = rng.integers(0, 3, 6 * units)
    tl, tr = np.array([0, 3, 0.0])[cohort], np.array([25, 25, 14.0])[cohort]
    seen = np.flatnonzero((x > tl) & (x <= tr))[:units]
    x, tl, tr = x[seen], tl[seen], tr[seen]
    k = np.searchsorted(visits, x)
    before = np.where(rng.random(units) < 0.4, np.maximum(k - 2, 0), k - 1)
    model = _fitted(
        np.maximum(visits[before], tl), np.minimum(visits[k], tr), tl, tr
    )
    assert model.maximum == "not proven"
    check = model.maximum_check()
    assert check.status == "proven" and check.gap <= PROVEN_WITHIN


def test_with_many_windows_nothing_is_said():
    d = MOST_WINDOWS + 1
    k = np.arange(d)
    rows = proof.Rows(k + 1, k + 2, k, k + 3, np.ones(d), d + 3)
    answer = window_ceiling(rows, np.full(d + 3, 1 / (d + 3)))
    assert (answer.top, answer.exists, answer.boxes) == (None, False, 0)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("size", [1000.0, 0.001])
def test_the_gap_is_in_the_units_of_the_weights(size):
    """As ``maximum_gap`` is: of the likelihood of the weights given."""

    def checked(xl, xr, tl, tr, n):
        rows = {"xl": xl, "xr": xr, "c": [2] * 4, "tl": tl, "tr": tr, **KM}
        plain = sp.Turnbull.fit(**rows, n=n).maximum_check()
        w = size * np.array(n, dtype=float)
        return plain, sp.Turnbull.fit(**rows, w=w).maximum_check()

    inf = np.inf
    plain, weighted = checked(
        [3, 2, 1, 0],
        [4, 4, 3, 2],
        [1, 1, -inf, -inf],
        [4, 4, inf, 3],
        [6, 7, 4, 2],
    )
    assert plain.status == weighted.status == "beaten"
    assert weighted.by == pytest.approx(size * plain.by, rel=1e-4)
    plain, weighted = checked(
        [0, 1, 0, 3], [1, 3, 1, 4], [0, 0, 0, 2], [4, 4, 2, 4], [1, 1, 30, 4]
    )
    assert plain.status == weighted.status == "proven"
    # (the search may end at other boxes: within the limit, times the weights)
    assert 1e-3 < weighted.gap / (size * plain.gap) < 1e3


#: Theorem 16's rows, and its lower and higher peak
PEAKS = proof.Rows(
    np.array([3, 2, 1, 0]),
    np.array([3, 3, 2, 1]),
    np.array([1, 1, 0, 0]),
    np.array([3, 3, 3, 2]),
    np.array([6.0, 7, 4, 2]),
    4,
)
LOWER = np.array([0.25, 0, 0.25, 0.5])
HIGHER = np.array([0, 8, 1, 27]) / 36


def test_the_least_masses_of_the_windows_are():
    """Theorem 31 (iii): of masses that are likely enough."""
    rng = np.random.default_rng(93)
    asked = 0
    for _ in range(40):
        problem = Windows(_block(rng))
        start = rng.dirichlet(np.ones(problem.K))
        best = problem.climb(start, 5000)
        floor = problem.value(best) - 1.0
        least = problem.smallest(floor)
        for _ in range(60):
            other = rng.dirichlet(np.full(problem.K, 0.5))
            p = best + rng.random() * (other - best)
            if problem.value(p) >= floor:
                asked += 1
                assert np.all(problem.V @ p >= least)
    assert asked > 500


def test_with_boxes_left_over_there_is_no_ceiling():
    """A search that is stopped soon has shown little, and says so."""
    rng = np.random.default_rng(94)
    stopped = 0
    for _ in range(30):
        rows = _block(rng)
        problem = Windows(rows)
        start = np.full(rows.K, 1 / rows.K)
        first = window_ceiling(rows, start, 1.01 * problem.for_one_box())
        if first.top is None:
            assert first.stopped == "limit"
            stopped += 1
    assert stopped >= 15


def test_where_there_is_no_best_answer_none_is_said_to_be():
    rng = np.random.default_rng(95)
    met = 0
    while met < 8:
        rows = _block(rng)
        if npmle_existence(*rows)[0] != "does not exist":
            continue
        met += 1
        start = np.full(rows.K, 1 / rows.K)
        assert not window_ceiling(rows, start, 2_000_000).exists


def test_between_two_peaks_the_second_order_does_not_forget_the_other():
    """Theorem 30 in boxes about the lower peak that reach out to the higher
    one: they are not settled, or by as much as it is higher."""
    problem = Windows(PEAKS)
    low, high = problem.V @ LOWER, problem.V @ HIGHER
    floor = problem.value(LOWER)
    for share in np.linspace(0, 1, 41):
        p = LOWER + share * (HIGHER - LOWER)
        w = problem.V @ p
        l = np.minimum(low, w) * (1 - 1e-9)
        u = np.minimum(np.maximum(low, w) * (1 + 1e-9), 1.0)
        rise = problem.rise(l, u, LOWER, floor)
        assert rise is None or problem.value(p) <= floor + rise + 1e-10
    l, u = np.minimum(low, high) * 0.99, np.minimum(1, 1.01 * high)
    assert problem.rise(l, np.maximum(u, low), LOWER, floor) is None


@pytest.mark.parametrize("n", [[5.0, 7, 4, 2], [6.0, 7.7, 4, 2]])
def test_the_windows_bend_most_where_they_are_least_likely(n):
    """Theorem 30: with these counts the lower peak has the window that is
    nearly the whole, and is not the highest in a box with both."""
    problem = Windows(PEAKS._replace(n=np.array(n)))
    low, high = (
        problem.settled(problem.climb(p, 20000)) for p in (HIGHER, LOWER)
    )
    floor, by = problem.value(low), problem.value(high) - problem.value(low)
    assert by > 0.02
    a, b = problem.V @ low, problem.V @ high
    l, u = np.minimum(a, b) * 0.9999, np.minimum(np.maximum(a, b) * 1.0001, 1)
    rise = problem.rise(l, u, low, floor)
    assert rise is None or rise >= by


@pytest.mark.parametrize("ends", [2, 5, 7])
@pytest.mark.parametrize("cut", [1, 2])
def test_a_piece_left_without_the_mass_it_needs_is_not_forgotten(ends, cut):
    """Theorem 30 about masses that are no peak: the slope of a piece without
    mass is above 0, and counts."""
    # Units in the first piece (of which ``cut`` truncated at the end of the
    # second), in the last, in the first two and in the last two
    problem = Windows(
        proof.Rows(
            np.array([0, 0, 2, 0, 1]),
            np.array([0, 0, 2, 1, 2]),
            np.zeros(5, dtype=int),
            np.array([1, 2, 2, 2, 2]),
            np.array([cut, ends, ends, 10.0, 10.0]),
            3,
        )
    )
    best = problem.settled(problem.climb(np.full(3, 1 / 3), 20000))
    # The best without the middle piece, where the others have slope 0
    shares = np.linspace(0.3, 0.7, 4001)
    p = max((np.array([q, 0.0, 1.0 - q]) for q in shares), key=problem.value)
    a, b = problem.V @ p, problem.V @ best
    l, u = np.minimum(a, b) * 0.999, np.maximum(a, b) * 1.001
    floor = problem.value(p)
    rise = problem.rise(l, np.minimum(u, 1.0), p, floor)
    assert problem.value(best) > floor + 0.01
    assert rise is not None
    assert problem.value(best) <= floor + rise + 1e-10


def _searched(rows):
    n = np.asarray(rows.n, dtype=float)
    start = np.full(rows.K, 1 / rows.K)
    return proof.search(rows.lo, rows.hi, rows.wl, rows.wh, n, start)


def _beside(first, second):
    """The rows of both, the second on pieces after those of the first."""
    K = first.K
    return proof.Rows(
        *(np.concatenate([a, b + K]) for a, b in zip(first[:4], second[:4])),
        np.concatenate([first.n, second.n]),
        K + second.K,
    )


def test_what_the_other_rows_need_is_asked_for():
    """That there is a best answer holds of all the rows, not only of those
    that the ceiling is of."""
    assert _searched(PEAKS).exists
    # Beside rows of failures that have none (Theorem 11)
    at, end = np.array([0, 1]), np.array([1, 1])
    none = proof.Rows(at, at, at, end, np.ones(2), 2)
    assert npmle_existence(*none)[0] == "does not exist"
    assert not _searched(_beside(PEAKS, none)).exists
    # (and of failures of which a row more is left when they are simplified)
    at, start = np.array([1, 2, 0]), np.array([1, 1, 0])
    none = proof.Rows(
        at, at, start, np.array([2, 2, 1]), np.array([2.0, 1, 3]), 3
    )
    assert npmle_existence(*none)[0] == "does not exist"
    assert not _searched(_beside(PEAKS, none)).exists
    # With a row left out that a best answer of the others leaves no mass
    # (Theorem 12): it is of the piece that the higher peak leaves empty
    alone = proof.Rows(
        *(np.append(a, 0) for a in PEAKS[:4]), np.append(PEAKS.n, 1.0), 4
    )
    assert not _searched(alone).exists


def test_the_masses_of_a_fit_are_all_of_them():
    """Some of it lies after the last time of the ladder, where a unit still
    ran."""
    model = _curve([1, 2, 3, 4, 5], [0, 0, 0, 1, 1], [0, 0, 1, 1, 2])
    *rows, n, p = turnbull.fitted_masses(model.data, model.x, model.R)
    assert model.R[-1] > 0.1
    assert p.sum() == pytest.approx(1.0, abs=1e-12)
    given = proof.Rows(*rows, n, len(p))
    short = proof.prove(*rows, n, p, move=False).gap
    assert np.isfinite(proof.log_likelihood(given, p)[0])
    assert short == pytest.approx(0.0, abs=1e-6)


def _curve(x, c, tl):
    return sp.Turnbull.fit(x, c=c, tl=tl, **KM)


@pytest.mark.filterwarnings("ignore")
def test_a_check_that_cannot_tell_says_why(monkeypatch):
    args = ([3, 2, 1, 0], [4, 4, 3, 2], [1, 1, 0, 0], [4, 4, 9, 3])
    model = _fitted(*args, [3, 7, 4, 2])
    for name, value, said in (
        ("MOST_WINDOWS", 1, "more than 1 are not tried"),
        ("MOST_WORK", 1, "too many different intervals"),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(ceiling, name, value)
            check = model.maximum_check()
        assert check.status in ("not known", "exists")
        assert said in check.why


@pytest.mark.filterwarnings("ignore")
def test_beaten_says_whether_by_another_peak():
    args = ([3, 2, 1, 0], [4, 4, 3, 2], [1, 1, -np.inf, -np.inf])
    model = _fitted(*args, [4, 4, np.inf, 3], [6, 7, 4, 2])
    assert "another peak" in model.maximum_check().why
    # A fit that is stopped early
    x = {"xl": [0, 1, 0, 3], "xr": [1, 3, 1, 4], "n": [1, 1, 30, 4]}
    window = {"tl": [0, 0, 0, 2], "tr": [4, 4, 2, 4]}
    early = sp.Turnbull.fit(**x, c=[2] * 4, **window, max_iter=3, **KM)
    assert "stopped short of its peak" in early.maximum_check().why


@pytest.mark.filterwarnings("ignore")
def test_a_slow_search_is_not_taken_for_a_second_peak():
    """The EM is short of the better masses after 20,000 steps, but the
    likelihood never falls on the straight line to them."""
    model = _fitted(
        [2, 1, 2, 2, 3, 3, 4, 3],
        [5, 3, 5, 5, 5, 5, 6, 4],
        [0, 1, 0, 0, 0, 1, 2, 2],
        [6, 5, 5, 5, 6, 6, 6, 4],
        [2, 5, 4, 8, 5, 5, 9, 8],
    )
    check = model.maximum_check()
    assert check.status == "beaten"
    assert "stopped short of its peak" in check.why


@pytest.mark.filterwarnings("ignore")
def test_a_window_that_could_be_all_but_empty_is_the_reason():
    """The search ends there with work left, and says so."""
    late = np.array([0.444, 0, 0.688, 4.914, 0.952])
    end = np.array([21.607, 19.938, 24.8, 27.573, 22.742])
    of = np.array([int(k) for k in "010234031300124014121300040410"])
    xl = np.array(
        [3, 9, 6, 6, 9, 21, 3, 4.914, 7.5, 22.5, 7.5, 7.5, 3, 13.5, 4.5]
        + [4.5, 12, 1.5, 6, 10.5, 4.5, 25.5, 1.5, 6, 3, 1.5, 10.5, 3, 0, 9]
    )
    xr = np.where(xl == 4.914, 6.0, xl + 1.5)
    model = _fitted(xl, xr, late[of], end[of], None)
    why = model.maximum_check().why
    assert "next to no probability" in why and "limit" not in why


def test_the_most_of_a_window_is_true_after_any_number_of_steps():
    """Theorem 3: the slope that is left after few steps counts."""
    rng = np.random.default_rng(97)
    for _ in range(20):
        problem = Windows(_block(rng))
        for c, v, most in zip(problem.own, problem.V, problem.alone):
            for steps in (0, 1, 100):
                assert problem._alone(c, v, steps) >= most - 1e-9
            for _ in range(20):
                p = rng.dirichlet(np.ones(problem.K))
                with np.errstate(divide="ignore"):
                    chance = np.log(problem.S @ p) - np.log(v @ p)
                here = float(c[c > 0] @ chance[c > 0])
                assert here <= problem._alone(c, v, 1) + 1e-9


def test_with_a_window_for_each_unit_little_is_worked_out(monkeypatch):
    """What each window's rows can add is not asked for, and the steps of the
    EM count as work."""
    monkeypatch.setattr(Windows, "alone", property(lambda self: 1 / 0))
    d = 60
    at = np.arange(d)
    rows = proof.Rows(at + 1, at + 3, at, at + 4, np.ones(d), d + 4)
    start = np.full(rows.K, 1 / rows.K)
    answer = window_ceiling(rows, start)
    assert (answer.stopped, answer.windows) == ("windows", d)
    assert 0 < answer.work <= 0.25 * ceiling.MOST_WORK
    assert window_ceiling(rows, start, 1000.0).work <= 250


def test_the_limit_is_of_all_the_blocks_together(monkeypatch):
    one = window_ceiling(PEAKS, np.full(4, 1 / 4)).work
    both = _beside(PEAKS, PEAKS)
    assert _searched(both).gap is not None
    monkeypatch.setattr(ceiling, "MOST_WORK", 1.5 * one)
    assert _searched(PEAKS).gap is not None
    found = _searched(both)
    assert found.gap is None and found.stopped in ("size", "limit")
