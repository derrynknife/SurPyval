"""The coverage count shared by the calibration studies and
``Parametric.coverage_check`` (``surpyval/utils/_coverage.py``)."""

import numpy as np

from surpyval.tests.calibration import _montecarlo
from surpyval.utils._coverage import coverage_counts, covered, rate_se


def test_a_nan_end_is_a_miss_and_every_replicate_is_counted_once():
    lower = np.array([[0.0, 0.0], [2.0, np.nan], [-1.0, 0.0], [3.0, 1.0]])
    upper = np.array([[1.0, 1.0], [3.0, 1.0], [0.2, np.nan], [2.0, 0.0]])
    truth = np.array([0.5, 0.5])
    counts = coverage_counts(lower, upper, truth)
    # an inverted interval ([3, 2], [1, 0]) is a miss on one side only
    assert counts.hits.tolist() == [1, 1]
    assert counts.below.tolist() == [1, 1]
    assert counts.above.tolist() == [2, 0]
    assert counts.missing.tolist() == [0, 2]
    total = counts.hits + counts.below + counts.above + counts.missing
    assert total.tolist() == [4, 4]
    assert counts.coverage.tolist() == [0.25, 0.25]


def test_one_sided_bounds_have_an_infinite_end():
    counts = coverage_counts([0.1, 0.9], [np.inf, np.inf], 0.5)
    assert counts.hits.tolist() == [1] and counts.above.tolist() == [1]
    assert counts.below.tolist() == [0]


def test_the_studies_count_with_the_package_engine():
    """``_montecarlo`` takes ``covered`` and ``rate_se`` from the package:
    one engine, the studies' coverages its counts over the replicates."""
    assert _montecarlo.covered is covered
    assert _montecarlo.rate_se is rate_se
    rng = np.random.default_rng(3)
    lower = rng.normal(size=(50, 3)) - 1.0
    upper = lower + rng.uniform(0.0, 2.5, size=(50, 3))
    lower[4, 1] = np.nan
    cov = _montecarlo.check_coverage(
        lower, upper, 0.0, 0.5, "engine", slack=1.0, pooled=False
    )
    assert (
        cov.tolist() == (coverage_counts(lower, upper, 0.0).hits / 50).tolist()
    )


def test_a_bound_at_the_truth_covers():
    """An end equal to the truth holds it (a closed interval)."""
    counts = coverage_counts([0.5, 0.2, 0.5], [0.9, 0.5, 0.5], 0.5)
    assert counts.hits.tolist() == [3]
    assert covered([0.5], [0.5], 0.5).tolist() == [True]
