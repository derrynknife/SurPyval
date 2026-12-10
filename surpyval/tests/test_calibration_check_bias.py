"""The calibration studies' check of reported standard errors against
the spread (``check_bias``), on replicates where a fit gave an estimate
but no standard error (#1599)."""

import numpy as np
import pytest

from surpyval.tests.calibration._montecarlo import check_bias


def test_a_replicate_with_no_standard_error_is_left_out_of_sd_and_rms():
    rng = np.random.default_rng(0)
    est = rng.normal(5.0, 1.0, size=(400, 1))
    se = np.ones((400, 1))
    check_bias(est, 5.0, "clean", standard_errors=se)
    # one runaway estimate whose standard error is NaN: before, its
    # estimate entered the sd (huge) and the rms left it out, so the
    # ratio collapsed towards 0 and the check failed on the harness
    est[7, 0] = 1e6
    se[7, 0] = np.nan
    check_bias(est, 5.0, "one fit with no error", standard_errors=se,
               slack=1e9)  # fmt: skip


def test_the_ratio_is_unchanged_where_every_error_is_reported(capsys):
    rng = np.random.default_rng(1)
    est = rng.normal(5.0, 1.0, size=(400, 2))
    se = np.full((400, 2), 1.0)
    check_bias(est, 5.0, "x", standard_errors=se)
    out = capsys.readouterr().out
    sd = est.std(axis=0, ddof=1)
    for k in range(2):
        assert f"x se / sd [{k}]: {1.0 / sd[k]:.4f}" in out
    assert "with no standard error" not in out


def test_a_wrong_standard_error_still_fails():
    rng = np.random.default_rng(2)
    est = rng.normal(5.0, 1.0, size=(400, 1))
    with pytest.raises(AssertionError, match="se / sd"):
        check_bias(est, 5.0, "x", standard_errors=np.full((400, 1), 3.0))
