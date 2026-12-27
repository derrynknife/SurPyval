"""``utils._peak_count`` against functions whose peaks are known, and against
climbs from a grid."""

import numpy as np
import pytest

from surpyval.utils import box_proof as bp
from surpyval.utils import enclosures as en
from surpyval.utils._peak_count import _curving_up, count_levels
from surpyval.utils.enclosures import Iv


def _bumps(rng, d):
    centres = rng.uniform(-3, 3, (3, d))
    scales = np.exp(rng.uniform(-0.7, 0.7, (3, d)))

    def terms(p):
        out = None
        for c, s in zip(centres, scales):
            one = 0.0
            for i in range(d):
                one = one - 0.5 * ((p[i] - c[i]) * s[i]).square()
            out = one if out is None else en.logaddexp(out, one)
        return out

    return terms


@pytest.mark.parametrize("d", [1, 2])
@pytest.mark.parametrize("seed", range(8))
def test_every_climb_ends_at_a_peak_that_is_counted(d, seed):
    terms = _bumps(np.random.default_rng([51, d, seed]), d)
    found = count_levels(terms, [-4.0] * d, [4.0] * d)
    assert found.complete and found.balance == 1
    axis = np.linspace(-3.5, 3.5, 7)
    starts = np.stack(np.meshgrid(*[axis] * d), axis=-1).reshape(-1, d)
    peaks = [p for p in found.points if p.up == 0]
    seen = set()
    for start in starts:
        at = bp.climb(terms, start)
        if bp.local_maximum(terms, at) is None:
            continue
        near = [
            k
            for k, p in enumerate(peaks)
            if np.all((p.lo - 1e-6 <= at) & (at <= p.hi + 1e-6))
        ]
        assert len(near) == 1
        seen.add(near[0])
    assert len(seen) == found.peaks


def test_peaks_pits_and_saddles():
    """``-(x^2 - 1)^2 - (y^2 - 1)^2``: four peaks, four saddles and a pit."""

    def terms(p):
        return -sum(
            ((q.square() - 1.0).square() for q in p[1:]),
            (p[0].square() - 1.0).square(),
        )

    found = count_levels(terms, [-2.0, -2.1], [2.2, 2.3])
    assert found.complete and found.peaks == 4 and found.balance == 1
    assert sorted(p.up for p in found.points) == [0] * 4 + [1] * 4 + [2]
    for point in found.points:
        middle = 0.5 * (point.lo + point.hi)
        assert np.all(point.lo <= np.round(middle))
        assert np.all(np.round(middle) <= point.hi)


def test_no_count_where_the_second_derivative_is_0():
    """``-x^4`` has a peak at 0, and a flat one: no box there can be
    closed. Nor can one round a ridge."""
    flat = count_levels(
        lambda p: -p[0].square().square(), [-1.0], [1.5], boxes=2000
    )
    assert not flat.complete and not flat.points
    # Where the slope is lost to rounding (half of the least float is 0)
    small = count_levels(
        lambda p: -p[0].square().square(), [6e-109], [8e-109], boxes=2000
    )
    assert not small.points
    ridge = count_levels(
        lambda p: -(p[0] - p[1]).square(), [-1, -1], [1.5, 1.4], boxes=2000
    )
    assert not ridge.complete


def test_a_point_on_a_cut_is_counted_once():
    """The first cut goes through the peak."""
    found = count_levels(
        lambda p: -p[0].square() - p[1].square(), [-1, -1], [1, 1]
    )
    assert found.complete and len(found.points) == 1


def test_a_point_on_the_regions_edge_is_not_told():
    found = count_levels(lambda p: -p[0].square(), [0.0], [1.0], boxes=500)
    assert not found.complete


def test_none_in_the_region():
    found = count_levels(lambda p: p[0] - p[1].square(), [0, -1], [1, 1])
    assert found.complete and not found.points and found.balance == 0


def test_the_signs_of_the_eigenvalues():
    rng = np.random.default_rng(52)
    told = 0
    for _ in range(300):
        d = int(rng.integers(1, 5))
        A = rng.normal(size=(d, d))
        A = A + A.T
        half = np.full((d, d), 10.0 ** rng.uniform(-6, 0))
        up = _curving_up(Iv(A - half, A + half))
        if up is None:
            continue
        told += 1
        for _ in range(10):
            E = np.triu(rng.uniform(-1, 1, (d, d)))
            E = (E + np.triu(E, 1).T) * half
            assert np.sum(np.linalg.eigvalsh(A + E) > 0) == up
    assert told > 100
