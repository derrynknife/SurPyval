"""``utils.box_proof`` against a separate search: a fine grid and scipy, on
functions with several peaks, in one to three parameters."""

import numpy as np
import pytest
from scipy.optimize import minimize

from surpyval.utils import box_proof as bp
from surpyval.utils import enclosures as en
from surpyval.utils.enclosures import Iv

mp = pytest.importorskip("mpmath")


class _Numpy:
    log, exp, log1p = np.log, np.exp, np.log1p
    logaddexp = np.logaddexp


def _bumps(rng, d):
    """The log of a sum of normal bumps, a row for each bump's data."""
    k = 3
    centres = rng.uniform(-3, 3, (k, d))
    scales = np.exp(rng.uniform(-0.7, 0.7, (k, d)))
    weights = np.log(rng.uniform(0.3, 1.0, k))

    def terms(p, m=en):
        out = None
        for c, s, w in zip(centres, scales, weights):
            one = w
            for i in range(d):
                u = (p[i] - c[i]) * s[i]
                one = u * u * -0.5 + one
            out = one if out is None else m.logaddexp(out, one)
        return 3.0 * out

    return terms


def _highest(terms, d):
    """The highest point in [-4, 4]^d, by a grid and then Nelder-Mead."""
    axis = np.linspace(-4, 4, {1: 4001, 2: 201, 3: 41}[d])
    grid = np.meshgrid(*[axis] * d, indexing="ij")
    values = terms(grid, _Numpy)
    best = -np.inf, None
    for k in np.argsort(values.ravel())[::-1][:40:8]:
        start = np.array([g.ravel()[k] for g in grid])
        found = minimize(
            lambda p: -terms(list(p), _Numpy),
            start,
            method="Nelder-Mead",
            options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 4000},
        )
        if -found.fun > best[0]:
            best = -found.fun, found.x
    return best


@pytest.mark.parametrize("d", [1, 2, 3])
@pytest.mark.parametrize("seed", range(8))
def test_agrees_with_a_grid_search(d, seed):
    terms = _bumps(np.random.default_rng([d, seed]), d)
    top, at = _highest(terms, d)
    lo, hi = [-4.0] * d, [4.0] * d
    at = bp.climb(terms, at)
    found = bp.prove_maximum(terms, at, lo, hi, -np.inf)
    assert found.status == "proven" and found.exists and found.only_one
    assert found.gap < 1e-6
    assert np.all(found.peak.within < 1e-6)
    # Just under the top nothing is proven, and a higher point is found
    under = bp.nowhere_above(terms, lo, hi, top - 1e-4)
    assert under.status == "higher"
    assert terms(list(under.point), _Numpy) > top - 1e-4
    assert bp.nowhere_above(terms, lo, hi, top + 1e-3).status == "proven"


@pytest.mark.parametrize("seed", range(6))
def test_a_lower_peak(seed):
    """From any peak but the highest: higher, and yet a local maximum."""
    rng = np.random.default_rng([9, seed])
    terms = _bumps(rng, 2)
    top, _ = _highest(terms, 2)
    seen = 0
    for start in rng.uniform(-3, 3, (12, 2)):
        at = bp.climb(terms, start)
        value = terms(list(at), _Numpy)
        near = bp.local_maximum(terms, at)
        if value > top - 1e-3 or near is None:
            continue
        seen += 1
        found = bp.prove_maximum(terms, at, [-4, -4], [4, 4], -np.inf)
        assert found.status == "higher"
        assert terms(list(found.point), _Numpy) > value + 1e-6
        # Nothing within the box is higher, by a search
        for p in rng.uniform(near.lo, near.hi, (200, 2)):
            assert terms(list(p), _Numpy) <= value + near.gap + 1e-12
    if seed == 0:
        assert seen


def test_the_ceilings_hold_in_exact_arithmetic():
    """Values and slopes at random points of random boxes, to 40 digits."""
    rng = np.random.default_rng(11)
    x = np.exp(rng.normal(size=7))

    def terms(p, m=en):
        b = m.exp(p[1])
        z = b * (m.log(m.constant(x) if m is en else x) - p[0])
        return p[1] + z - m.exp(z) - p[2] * m.log1p(m.exp(z - p[2]))

    lo = rng.uniform(-1, 1, (40, 3))
    hi = lo + 10.0 ** rng.uniform(-6, 0, (40, 3))
    out = bp.evaluate(terms, lo, hi, 2)
    with mp.workdps(40):

        def exact(*p):
            b, total = mp.exp(p[1]), mp.mpf(0)
            for xi in x:
                z = b * (mp.log(mp.mpf(float(xi))) - p[0])
                total += (
                    p[1] + z - mp.exp(z) - p[2] * mp.log1p(mp.exp(z - p[2]))
                )
            return total

        for k in range(40):
            for s in rng.uniform(size=(3, 3)):
                p = [
                    mp.mpf(a) + mp.mpf(u) * (mp.mpf(b) - mp.mpf(a))
                    for a, b, u in zip(
                        lo[k].tolist(), hi[k].tolist(), s.tolist()
                    )
                ]
                assert out.value.lo[k] <= exact(*p) <= out.value.hi[k]
                for i in range(3):
                    n = [int(i == j) for j in range(3)]
                    value = mp.diff(exact, tuple(p), tuple(n))
                    assert out.slope.lo[k, i] <= value <= out.slope.hi[k, i]
                    for j in range(i, 3):
                        m = [n[a] + int(a == j) for a in range(3)]
                        value = mp.diff(exact, tuple(p), tuple(m))
                        assert out.bend.lo[k, i, j] <= value
                        assert value <= out.bend.hi[k, i, j]


def test_a_maximum_on_an_edge():
    """A parameter held at 0, off which the likelihood falls; and one off
    which it rises, which is no peak."""

    def falls(p):
        return -(p[0] - 1.0).square() - p[1] * (1.0 + p[0].square())

    here = [1.0, 0.0]
    near = bp.local_maximum(falls, here, lower=[-np.inf, 0.0])
    assert near is not None and near.within[1] == 0
    assert near.lo[1] == 0 and near.gap < 1e-20
    found = bp.prove_maximum(
        falls, here, [-9, 0], [9, 9], -90.0, lower=[-np.inf, 0.0]
    )
    assert found.status == "proven" and found.only_one

    def rises(p):
        return -(p[0] - 1.0).square() + p[1] - p[1].square()

    assert bp.local_maximum(rises, here, lower=[-np.inf, 0.0]) is None


def test_the_highest_point_on_the_regions_end():
    """The slope settles every box but the end's own, whose face it is."""

    def terms(p):
        return p[0] - p[1].square()

    low = bp.nowhere_above(terms, [0, -1], [2, 1], 2.0 + 1e-9)
    assert low.status == "proven" and 2.0 <= low.ceiling <= 2.0 + 1e-9
    assert bp.nowhere_above(terms, [0, -1], [2, 1], 1.99).status == "higher"


def test_what_is_outside_counts():
    def terms(p):
        return -p[0].square()

    ask = [terms, [0.0], [-2.0], [2.0]]
    assert bp.prove_maximum(*ask, outside=-4.0).only_one
    close = bp.prove_maximum(*ask, outside=1e-7)
    assert close.status == "proven" and not close.exists
    assert 1e-7 <= close.gap < 1.01e-7
    assert bp.prove_maximum(*ask, outside=1e-3).status == "unfinished"
    assert bp.prove_maximum(*ask, outside=np.inf).status == "unfinished"


def test_a_likelihood_that_is_nowhere_finite_in_places():
    """An offset past the first failure: minus infinity there."""
    x = np.array([3.0, 4.0, 6.0])

    def terms(p):
        gap = x - p[0]
        return en.log(gap) - gap

    at = bp.climb(terms, [1.0])
    found = bp.prove_maximum(terms, at, [-20.0], [10.0], -60.0)
    assert found.status == "proven" and found.only_one


def test_gives_up_and_says_where():
    def ridge(p):
        return -(p[0] - p[1]).square()

    found = bp.prove_maximum(
        ridge, [0.0, 0.0], [-1, -1], [1, 1], -np.inf, within=0.0, boxes=500
    )
    assert found.status == "unfinished" and found.gap is None
    assert found.search.remaining > 0
    lo, hi = found.search.left
    assert np.all(lo >= -1) and np.all(hi <= 1) and np.all(lo < hi)


def test_the_boxes_round_the_peak_cover_the_region():
    rng = np.random.default_rng(12)
    for _ in range(50):
        d = int(rng.integers(1, 5))
        ends = np.sort(rng.uniform(-1.5, 1.5, (2, d)), axis=0)
        hole = bp.Peak(ends[0], ends[1], 0.0, None, 0.0)
        lo, hi = bp._around(-np.ones(d), np.ones(d), hole)
        for p in rng.uniform(-1, 1, (200, d)):
            in_hole = np.all((ends[0] <= p) & (p <= ends[1]))
            assert in_hole or np.any(np.all((lo <= p) & (p <= hi), axis=1))


def test_the_bound_on_the_second_derivatives():
    rng = np.random.default_rng(13)
    n, d = 200, 3
    middle = rng.normal(size=(n, d, d)) * np.exp(rng.normal(size=(n, 1, 1)))
    middle = middle + np.swapaxes(middle, 1, 2)
    half = np.exp(rng.uniform(-9, 1, (n, 1, 1))) * np.ones((n, d, d))
    r = np.exp(rng.normal(size=(n, d)))
    m = bp._curved(Iv(middle - half, middle + half), r)
    scale = r[:, :, None] * r[:, None, :]
    for _ in range(20):
        off = rng.uniform(-1, 1, (n, d, d))
        off = np.triu(off) + np.swapaxes(np.triu(off, 1), 1, 2)
        top = np.linalg.eigvalsh((middle + off * half) * scale)[:, -1]
        assert np.all(top <= m)
    tight = half[:, 0, 0] < 1e-3
    exact = np.linalg.eigvalsh(middle * scale)[:, -1]
    assert np.all(m[tight] - exact[tight] < 0.1 * (1 + np.abs(exact[tight])))


def test_a_term_with_no_derivatives():
    """It takes those of the whole sum with it: they are not the other
    terms' own."""

    def terms(p):
        rough = en.Jet((-(p[0].v - 1.0)).clip(high=0.0), order=0)
        return [-p[0].square(), 9.0 * rough]

    out = bp.evaluate(terms, [[0.0]], [[0.5]], 2)
    assert out.slope.lo[0, 0] == -np.inf and out.slope.hi[0, 0] == np.inf
    assert out.bend.hi[0, 0, 0] == np.inf
    found = bp.nowhere_above(terms, [-1.0], [2.0], 0.01)
    assert found.status == "proven"


def test_a_power_of_a_negative_number_is_never_taken_for_known():
    """``1 / (1 + e^((x - 1)^1))`` is highest at 1 among the ages from 1 on.
    Below 1 it is not defined: the power has every value there. So nothing is
    said to be the highest, and no box next to 1 is closed by its slope,
    though the slope from 1 on is below 0."""

    def bounded(p):
        return en.exp(en.log_expit(-en.power(p[0] - 1.0, 1.0)))

    def falls(p):
        return en.exp(-en.power(p[0] - 1.0, 1.0))

    from_1 = bp.evaluate(falls, np.array([[1.0]]), np.array([[2.0]]), 1)
    assert from_1.slope.hi[0, 0] < 0
    for terms in (bounded, falls):
        for at, answers in ((1.0, {"unfinished"}), (1.1, {"higher"})):
            found = bp.prove_maximum(
                terms, [at], [0.0], [3.0], -np.inf, boxes=2000
            )
            assert found.status in answers
            assert not (found.exists or found.only_one)


def test_an_overlap_is_bounded_only_where_both_ranges_are():
    """``e^log(x)`` and ``x + e^log(-x)`` are both ``max(x, 0)``, which has no
    slope at 0, though the overlap of the ranges of their slopes would be 0
    to 1."""

    def one(p):
        return en.exp(en.log(p[0]))

    def other(p):
        return p[0] + en.exp(en.log(-p[0]))

    box = np.array([[-1.0]]), np.array([[1.0]])
    first, second = (bp.evaluate(f, *box, 1).slope for f in (one, other))
    assert first.hi[0, 0] == np.inf and second.lo[0, 0] == -np.inf
    both = bp.evaluate(lambda p: en.intersect(one(p), other(p)), *box, 1)
    assert both.slope.lo[0, 0] == -np.inf and both.slope.hi[0, 0] == np.inf


def test_an_overlap_takes_the_one_way_that_is_bounded():
    """``x`` as itself and as ``e^log(x)``, from 0: the second has no bound on
    its slope there. Away from 0 it is the overlap."""

    def both(p):
        return en.intersect(en.exp(en.log(p[0])), p[0])

    out = bp.evaluate(both, np.array([[0.0], [1.0]]), np.array([[2.0]] * 2), 2)
    np.testing.assert_allclose(out.slope.lo[:, 0], 1.0, rtol=1e-14)
    np.testing.assert_allclose(out.slope.hi[:, 0], 1.0, rtol=1e-14)
    assert np.all(out.bend.lo[0] <= 0) and np.all(out.bend.hi[0] >= 0)
    assert np.all(np.isfinite(out.bend.size))


def test_slopes_that_cancel_are_not_taken_for_none():
    """``x - x`` has the slope 0, but its range is a little wider: a range
    that is 0 alone is that of a part that does not depend on ``x``."""
    box = np.array([[-1.0]]), np.array([[1.0]])
    slope = bp.evaluate(lambda p: p[0] - p[0], *box, 1).slope
    assert slope.lo[0, 0] < 0 < slope.hi[0, 0] < 1e-300


def test_a_power_of_what_has_no_end_says_nothing_of_its_slopes():
    """``e^x`` runs over at 1,000."""
    box = np.array([[0.0]]), np.array([[1000.0]])
    out = bp.evaluate(lambda p: en.power(en.exp(p[0]), 0.5), *box, 1)
    assert out.slope.lo[0, 0] == -np.inf and out.slope.hi[0, 0] == np.inf
    assert out.value.lo[0] <= 1.0 and out.value.hi[0] == np.inf


def test_a_power_below_0_says_nothing_of_its_slopes_from_0():
    box = np.array([[0.0]]), np.array([[1.0]])
    slope = bp.evaluate(lambda p: en.power(p[0], -1.0), *box, 1).slope
    assert slope.lo[0, 0] == -np.inf and slope.hi[0, 0] == np.inf
