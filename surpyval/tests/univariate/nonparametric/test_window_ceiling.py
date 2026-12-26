"""The slower ceiling for censored units with windows closed on both sides
(``Turnbull`` with the Kaplan-Meier option, ``model.maximum_check()``)."""

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.nonparametric import _npmle_proof as proof
from surpyval.univariate.nonparametric._turnbull_npmle import npmle_existence
from surpyval.univariate.nonparametric._window_ceiling import (
    MOST_WINDOWS,
    Windows,
    window_ceiling,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN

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
        answer = window_ceiling(rows, np.full(rows.K, 1 / rows.K), 120)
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
