"""What a reader found in ``box_proof`` and ``enclosures`` at 2a1a6bc1. Each
test says what should hold, and fails there. From the repository's root:
``python -m pytest research/best_answer/general/reader/test_faults.py``."""

from fractions import Fraction

import numpy as np
import pytest

from surpyval.utils import box_proof as bp
from surpyval.utils import enclosures as en
from surpyval.utils.enclosures import Iv, Jet


def test_1_slope_of_log1p_ratio_across_its_domain():
    y = Jet(Iv(np.array([-3.0]), np.array([1.0])), {0: Iv(1.0)})
    slope = en.log1p_ratio(y).g[0]
    assert slope.lo[0] <= 2 * np.log(2) - 4  # at y = -1/2: 2 (value - 2)


@pytest.mark.parametrize("ends", [(-3, 3), (-3, 4), (-4, 2), (-1.5, 2)])
def test_1_a_whole_proof_on_the_lower_peak(ends):
    """25.485 at -0.9694, and the fit's 10.007 at 0.9526."""

    def terms(p):
        bump = 40.0 * en.exp((p[0] - 1.0).square() * -8.0)
        return -en.log1p_ratio(p[0]) - 30.0 * p[0] + bump

    at = bp.climb(terms, [0.95])
    found = bp.prove_maximum(terms, at, [ends[0]], [ends[1]], -np.inf)
    assert found.status != "proven"


def test_2_a_level_below_the_peak_that_is_left_out():
    def terms(p):
        return -p[0].square()

    top = bp.peak(terms, [0.0])
    found = bp.nowhere_above(terms, [-10], [10], -8.0, top)
    assert found.status != "proven"  # -4.6 just outside the peak's box


def test_3_no_maximum_at_an_upper_end():
    def terms(p):  # highest at 1e9 - 1
        return -3e6 * (p[0] - 1e9 + 1.0).square()

    assert bp.local_maximum(terms, [1e9], upper=[1e9]) is None


@pytest.mark.parametrize("level", [3.0, 50.0])
def test_4_a_pole(level):
    found = bp.nowhere_above(lambda p: p[0].inverse(), [-1], [1], level)
    assert found.status != "proven"


def test_5_a_sum_that_overflows_on_the_way():
    x = np.array([-1.7e308, -1.7e308, 1.7e308, 1.7e308])
    total = Iv(x).sum()
    assert total.lo <= float(sum(map(Fraction, x.tolist()))) <= total.hi


def test_6_nan_is_not_0():
    x = np.array([1.0, 2.0, np.nan, 6.0])
    found = None
    try:
        found = bp.prove_maximum(
            lambda p: en.log(p[0]) - p[0] * x, [4 / 9], [0.01], [10.0], -13.8
        )
    except ValueError:
        pass
    assert found is None or found.status != "proven"


def test_7_within_is_kept():
    found = bp.prove_maximum(
        lambda p: -p[0].square(), [7e-4], [-2], [2], -4.0, within=1e-9
    )
    assert found.status != "proven" or found.gap <= 1e-9
