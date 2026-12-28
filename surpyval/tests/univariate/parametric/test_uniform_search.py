"""The search for the best ends of a Uniform on rows of any kind
(``docs/proofs/uniform_any.rst``). The seeds were fixed before the results
were seen."""

import numpy as np
import pytest

from surpyval.univariate.parametric.fitters import uniform_search as found_by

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


@pytest.mark.parametrize("seed", range(6))
def test_known_ages_alone_have_the_least_and_greatest(seed):
    x = np.random.default_rng(seed).uniform(3.0, 9.0, 12)
    no = np.full(12, inf)
    f = found_by.search(x, x, -no, no, np.full(12, True), np.ones(12))
    assert f.ended and not f.endless and f.gap <= 1e-6
    np.testing.assert_allclose([f.a, f.b], [x.min(), x.max()], rtol=1e-12)
    np.testing.assert_allclose(
        f.log_likelihood, -12 * np.log(np.ptp(x)), rtol=1e-12
    )


@pytest.mark.parametrize("seed", range(40))
def test_no_pair_of_a_fine_grid_is_above_what_it_finds(seed):
    rows = _data(seed, 4 + seed)
    alpha, beta = _possible(rows)
    if not alpha < beta:
        pytest.skip("one age is possible for all")
    f = found_by.search(*rows)
    assert f.ended, f
    out = (beta - alpha) * np.append(0.0, np.geomspace(1e-4, 300.0, 120))
    a, b = (v.ravel() for v in np.meshgrid(alpha - out, beta + out))
    high = np.max(found_by.value(found_by._Rows(*rows), a, b))
    assert high <= f.log_likelihood + f.gap + 1e-9
    own = found_by.value(found_by._Rows(*rows), f.a, f.b)[0]
    np.testing.assert_allclose(own, f.log_likelihood, atol=1e-8)


@pytest.mark.parametrize("seed", range(20))
def test_no_law_of_a_box_is_above_its_ceiling(seed):
    rng = np.random.default_rng(500 + seed)
    rows = found_by._Rows(*_data(500 + seed, 12))
    alpha, beta = _possible(rows[:])
    if not alpha < beta:
        pytest.skip("one age is possible for all")
    d = beta - alpha
    boxes, at = [], []
    for _ in range(300):
        a2, b1 = (d * v for v in rng.choice([0, 1e-3, 0.1, 1, 9, 99], 2))
        long_a, long_b = d * 10.0 ** rng.uniform(-3, 2, 2)
        a2, b1 = alpha - a2, beta + b1
        a1 = a2 - long_a if rng.random() < 0.7 else -inf
        b2 = b1 + long_b if rng.random() < 0.7 else inf
        # (without an end: laws up to ever so long)
        in_a = (
            np.append(0, rng.random(30))
            if a1 > -inf
            else (np.append(0, 10.0 ** rng.uniform(-3, 5, 30)))
        )
        in_b = (
            np.append(0, rng.random(30))
            if b2 < inf
            else (np.append(0, 10.0 ** rng.uniform(-3, 5, 30)))
        )
        a = a2 - long_a * in_a
        b = b1 + long_b * in_b
        boxes.append((a1, a2, b1, b2))
        at.append(np.max(found_by.value(rows, a, b)))
    boxes = np.array(boxes)
    with np.errstate(all="ignore"):
        ceilings = found_by._ceilings(rows, boxes)
        f = found_by.search(*rows)
        beside = found_by._beside(rows, boxes, (f.a, f.b, f.log_likelihood))
    assert np.all(np.array(at) <= ceilings + 1e-8)
    assert np.all(np.array(at) <= beside + 1e-8)
    assert np.isfinite(ceilings).mean() > 0.5


def test_a_best_that_is_a_limit_is_told():
    # All running from an age but one between two: a longer law is better
    s, e = np.array([2.0, 5.0, 6.0]), np.array([3.0, inf, inf])
    no = np.full(3, inf)
    w = np.array([1.0, 1.0, 1.0])
    known = np.full(3, False)
    f = found_by.search(s, e, -no, no, known, w)
    # (b - 5) (b - 6) (3 - 2) / (b - a) ^ 3 at a = 2 is best at a finite b
    assert f.ended and not f.endless
    np.testing.assert_allclose(f.a, 2.0, atol=1e-6)
    # and a unit that ran, in one more window, is best with b without end
    f = found_by.search(
        np.array([2.0, 5.0]),
        np.array([3.0, inf]),
        -no[:2],
        np.array([4.0, inf]),
        known[:2],
        w[:2],
    )
    assert f.endless


def test_a_search_cut_short_says_what_is_left():
    rows = _data(3, 60)
    whole = found_by.search(*rows)
    cut = found_by.search(*rows, most=1000.0)
    assert whole.ended and not cut.ended and cut.why
    assert cut.gap > whole.gap
    assert cut.log_likelihood <= whole.log_likelihood + whole.gap
    assert whole.log_likelihood <= cut.log_likelihood + cut.gap


def test_the_unit_and_the_way_of_counting_do_not_matter():
    s, e, t, r, known, w = _data(7, 30)
    f = found_by.search(s, e, t, r, known, w)
    g = found_by.search(*(1e3 * v + 40.0 for v in (s, e, t, r)), known, w)
    np.testing.assert_allclose([g.a, g.b], [1e3 * f.a + 40, 1e3 * f.b + 40])
    n = w.astype(int)
    h = found_by.search(
        *(np.repeat(v, n) for v in (s, e, t, r, known)), np.ones(n.sum())
    )
    np.testing.assert_allclose(
        [h.a, h.b, h.log_likelihood], [f.a, f.b, f.log_likelihood]
    )


@pytest.mark.parametrize("m", [60, 2000])
def test_the_boxes_do_not_grow_with_the_rows(m):
    f = found_by.search(*_data(1, m))
    assert f.ended and f.boxes < 2000
