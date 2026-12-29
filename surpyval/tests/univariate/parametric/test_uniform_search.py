"""The search for the best ends of a Uniform on rows of any kind
(``docs/proofs/uniform_any.rst``). The seeds were fixed before the results
were seen."""

import math
from fractions import Fraction

import numpy as np
import pytest

from surpyval.univariate.parametric.fitters import uniform_search as found_by
from surpyval.univariate.parametric.fitters._truncated_maximum import Rows

inf = np.inf


def _data(seed, m, late=0.5, shut=0.5):
    """Known ages, running, found and between two looks, in windows."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(10.0, 10.0 + rng.uniform(5.0, 40.0), m)
    t = np.where(rng.random(m) < late, x - rng.uniform(0, 20, m), -inf)
    r = np.where(rng.random(m) < shut, x + rng.uniform(0.01, 20, m), inf)
    kind = rng.choice(4, m, p=[0.4, 0.2, 0.15, 0.25])
    s = np.select(
        [kind == 2, kind == 3],
        [t, np.maximum(x - rng.uniform(0, 4, m), t)],
        x,
    )
    e = np.select(
        [kind == 1, kind == 3],
        [r, np.minimum(x + rng.uniform(0, 4, m), r)],
        x,
    )
    w = rng.integers(1, 4, m).astype(float)
    keep = ~((s == t) & (e == r))
    return tuple(v[keep] for v in (s, e, t, r, kind == 0, w))


def _possible(rows):
    s, e, _, _, known, _ = rows
    alpha = np.min(np.where(known, s, e), initial=inf)
    beta = np.max(np.where(known, e, s), initial=-inf)
    return alpha, beta


def _by_hand(rows, a, b):
    """The log-likelihood unit by unit, in fractions, with the logs last."""
    total = 0.0
    a, b = Fraction(a), Fraction(b)
    for s, e, t, r, known, w in zip(*rows):

        def length(low, high):
            low = a if low == -inf else max(a, Fraction(low))
            high = b if high == inf else min(b, Fraction(high))
            return max(high - low, Fraction(0))

        inside, window = Fraction(1) if known else length(s, e), length(t, r)
        if not inside or not window:
            return -inf
        share = inside / window
        total += w * (math.log(share.numerator) - math.log(share.denominator))
    return total


@pytest.mark.parametrize("seed", range(6))
def test_known_ages_alone_have_the_least_and_greatest(seed):
    x = np.random.default_rng(seed).uniform(3.0, 9.0, 12)
    no = np.full(12, inf)
    f = found_by.search(x, x, -no, no, np.full(12, True), np.ones(12))
    assert f.ended and f.law and f.gap <= 1e-6 and len(f.places) == 1
    assert (f.best.a, f.best.b) == (x.min(), x.max())
    np.testing.assert_allclose(
        f.best.log_likelihood, -12 * np.log(np.ptp(x)), rtol=1e-12
    )


@pytest.mark.parametrize("seed", range(40))
def test_no_pair_of_a_fine_grid_is_above_what_it_finds(seed):
    rows = _data(seed, 4 + seed)
    alpha, beta = _possible(rows)
    f = found_by.search(*rows)
    assert f.ended
    # (a law, or a limit that no law reaches: each is shown)
    assert f.law is not bool(f.best.limit_a or f.best.limit_b)
    assert f.law is not None
    out = (beta - alpha) * np.append(0.0, np.geomspace(1e-4, 300.0, 120))
    a, b = (v.ravel() for v in np.meshgrid(alpha - out, beta + out))
    top = f.best.log_likelihood
    assert np.max(found_by.value(found_by._Rows(*rows), a, b)) <= top + f.gap
    for one in f.places:
        if not (one.limit_a or one.limit_b):
            own = _by_hand(rows, one.a, one.b)
            np.testing.assert_allclose(own, one.log_likelihood, atol=1e-8)


@pytest.mark.parametrize("seed", range(20))
def test_no_law_of_a_box_is_above_its_ceiling(seed):
    rng = np.random.default_rng(500 + seed)
    rows = found_by._Rows(*_data(500 + seed, 12))
    alpha, beta = _possible(rows)
    # (what the box's sides are measured in: the ages are at -1 to 1 there)
    d = beta - alpha
    boxes, at = [], []
    for _ in range(300):
        a2, b1 = (d * v for v in rng.choice([0, 1e-3, 0.1, 1, 9, 99], 2))
        long_a, long_b = d * 10.0 ** rng.uniform(-3, 2, 2)
        a2, b1 = alpha - a2, beta + b1
        a1 = a2 - long_a if rng.random() < 0.7 else -inf
        b2 = b1 + long_b if rng.random() < 0.7 else inf
        # (without an end: laws up to ever so long)
        inside, beyond = rng.random((2, 30)), 10 ** rng.uniform(-3, 5, (2, 30))
        a = a2 - long_a * np.append(0, inside[0] if a1 > -inf else beyond[0])
        b = b1 + long_b * np.append(0, inside[1] if b2 < inf else beyond[1])
        boxes.append((a1, a2, b1, b2))
        at.append(np.max(found_by.value(rows, a, b)))
    boxes, at = np.array(boxes), np.array(at)
    best = found_by.search(*rows).best
    with np.errstate(all="ignore"):
        ceilings = found_by._ceilings(rows, boxes)
        beside = found_by._beside(rows, boxes, best[:3])
    assert np.all(at <= ceilings + 1e-8)
    assert np.all(at <= beside + 1e-8)
    assert np.isfinite(ceilings).mean() > 0.5


@pytest.mark.parametrize("seed", range(5))
def test_the_units_of_the_ages_and_of_counting_do_not_matter(seed):
    s, e, t, r, known, w = _data(seed, 30)
    f = found_by.search(s, e, t, r, known, w)
    ends = [f.best.a, f.best.b]
    for unit, start in ((1e-6, 0.0), (1e6, 0.0), (1e3, 40.0)):
        ages = (unit * v + start for v in (s, e, t, r))
        g = found_by.search(*ages, known, w).best
        there = [(g.a - start) / unit, (g.b - start) / unit]
        np.testing.assert_allclose(there, ends, rtol=1e-6)
    n = w.astype(int)
    one_by_one = (np.repeat(v, n) for v in (s, e, t, r, known))
    g = found_by.search(*one_by_one, np.ones(n.sum())).best
    np.testing.assert_allclose(g[:3], f.best[:3])
    # (and the ages turned round)
    g = found_by.search(-e, -s, -r, -t, known, w).best
    np.testing.assert_allclose([-g.b, -g.a], ends, rtol=1e-6)


@pytest.mark.parametrize("seed", range(5))
def test_a_window_that_ends_far_beyond_every_age_is_one_without_an_end(seed):
    s, e, t, r, known, w = _data(seed, 30)
    f = found_by.search(s, e, t, r, known, w)
    far = np.isinf(r)
    g = found_by.search(
        s,
        np.where(far & np.isinf(e), 1e13, e),
        t,
        np.where(far, 1e13, r),
        known,
        w,
    )
    assert f.ended and g.ended
    np.testing.assert_allclose(g.best[:3], f.best[:3], rtol=1e-6)


def test_a_search_cut_short_says_what_is_left():
    rows = _data(3, 60)
    whole = found_by.search(*rows)
    cut = found_by.search(*rows, most=1000.0)
    assert whole.ended and not cut.ended and cut.why and cut.law is None
    assert cut.gap > whole.gap
    top, seen = whole.best.log_likelihood, cut.best.log_likelihood
    assert seen <= top + whole.gap and top <= seen + cut.gap


@pytest.mark.parametrize("m", [60, 2000])
def test_the_boxes_do_not_grow_with_the_rows(m):
    f = found_by.search(*_data(1, m))
    assert f.ended and f.boxes < 1000


# -- what solve() makes of it


def _solved(*rows, **more):
    """Of rows ``(start, end, tl, tr, n)``."""
    s, e, t, r, n = (np.array(v, dtype=float) for v in zip(*rows))
    return found_by.solve(Rows(s, e, t, r, n, s == e), **more)


def test_two_peaks_of_late_entries():
    # The example of the page (Theorem 4)
    found = _solved(
        (8, 8, -inf, inf, 1),
        (26, 26, 24, inf, 1),
        (5, inf, 4, inf, 6),
        (19, inf, 8, inf, 5),
    )
    assert found.exists and found.ended and not found.level
    np.testing.assert_allclose(
        found.peaks,
        [[8, 26, -8.30583], [8, 34.7944, -8.30991]],
        rtol=2e-6,
    )
    assert found.limit == -inf and found.toward == ""


def test_a_running_unit_alone_past_every_window_wants_no_end():
    # b / (b - 5) and one that is over by 4: as b grows the unit that ran to
    # 5 counts for less and less, and nothing else sees b
    found = _solved((2, 2, 1, 4, 1), (3, 3, 1, 4, 1), (5, inf, 1, inf, 1))
    assert found.exists is False and found.ended
    assert found.toward == "an ever wider Uniform, whose b has no limit"
    # (1 / (4 - 2)) ^ 2, and 1 for the one still running
    np.testing.assert_allclose(found.limit, -2 * np.log(2))


def test_a_unit_that_failed_by_the_end_of_its_window():
    # 1: known to have failed by 3, its window's end; with a at 3 that is sure
    found = _solved((1, 3, 0, 3, 1), (4, 4, -inf, inf, 1), (5, 5, 2, inf, 1))
    assert found.exists is False and found.ended
    assert "begins at 3" in found.toward and "`tr`" in found.toward
    np.testing.assert_allclose(found.limit, -2 * np.log(2))
    # and the mirror image
    found = _solved((5, 7, 5, 8, 1), (4, 4, -inf, inf, 1), (3, 3, -inf, 6, 1))
    assert found.exists is False and "ends at 5" in found.toward
    np.testing.assert_allclose(found.limit, -2 * np.log(2))


def test_without_windows_by_the_mean_ages():
    # Theorem 3 (d): the found failed older on average than those that run
    found = _solved(
        (-inf, 6, -inf, inf, 1),
        (-inf, 3, -inf, inf, 1),
        (4, inf, -inf, inf, 2),
    )
    assert found.exists and found.ended and "Theorems 3" in found.theorems
    found = _solved(
        (-inf, 4, -inf, inf, 1),
        (-inf, 3, -inf, inf, 1),
        (4, inf, -inf, inf, 2),
    )
    assert found.exists is False
    assert "neither of whose ends has a limit" in found.toward
    np.testing.assert_allclose(found.limit, -4 * np.log(2), rtol=1e-6)


def test_every_b_is_as_good_past_the_last_failure():
    # Theorem 1: no window goes further than the last failure
    found = _solved((2, 2, 1, 4, 1), (3, 3, 1, 5, 1), (5, 5, 1, 5, 1))
    assert found.level and found.peaks[0][:2] == (2, 5)


def test_what_needs_no_search():
    # all agree with the ages 3 to 5
    found = _solved((3, inf, -inf, inf, 1), (-inf, 5, -inf, inf, 1))
    assert found.level and found.peaks == ((3.0, 5.0, 0.0),)
    # a failure at the end of its own window, and at the start of it
    found = _solved((3, 3, 0, 3, 1), (4, 4, 0, inf, 1))
    assert found.exists is False and found.limit == inf
    assert "begins ever nearer to 3" in found.toward
    found = _solved((3, 3, 0, inf, 1), (4, 4, 4, inf, 1))
    assert "ends ever nearer to 4" in found.toward
    # one age only
    found = _solved((3, 3, 0, inf, 2), (3, inf, 0, inf, 1))
    assert found.exists is False and "narrower" in found.toward


def test_rows_that_all_allow_one_age_and_no_more():
    # Failed by 3, or running past it: any narrow law about 3 with a third
    # before it is as good as the others
    found = _solved((3, inf, 0, inf, 2), (1, 3, 0, inf, 1))
    assert found.level and found.exists and found.ended
    a, b, high = found.peaks[0]
    assert (3 - a) / (b - a) == pytest.approx(1 / 3)
    assert high == pytest.approx(np.log(1 / 3) + 2 * np.log(2 / 3))
    # With late entries a wide one can be better: it begins at 2, where the
    # window of the first unit nearly does, and has no end for the second
    rows = [
        np.array(v, dtype=float)
        for v in zip((1.9, 3, 1.9, 9), (3, 9, -inf, 9.5), (3, 20, 2.9, inf))
    ]
    s, e, t, r = rows
    n = np.array([1.0, 1.0, 5.0])
    found = found_by.solve(Rows(s, e, t, r, n, s == e))
    out = np.append(0.0, np.geomspace(1e-3, 300.0, 200))
    a, b = (v.ravel() for v in np.meshgrid(3 - out, 3 + out))
    none = np.full(3, False)
    grid = found_by.value(found_by._Rows(s, e, t, r, none, n), a, b)
    top = max((one[2] for one in found.peaks), default=-inf)
    assert found.ended
    assert np.nanmax(grid) <= max(top, found.limit) + found.gap
