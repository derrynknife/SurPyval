"""The calibration studies' check of reported standard errors against
the spread (``check_bias``), on replicates where a fit gave an estimate
but no standard error (#1599, #1668).

The rule (the maintainer's decision of 16 December 2026, DECISIONS.md):
``rms(se) / sd`` is taken over the same replicates, those with a finite
estimate and a finite standard error, in the full run and in the smoke
run alike.
"""

import contextlib
import io
import math

import numpy as np
import pytest

from surpyval.tests.calibration import _montecarlo as mc
from surpyval.tests.calibration._montecarlo import check_bias, se_over_sd


@pytest.fixture(autouse=True)
def full(monkeypatch):
    monkeypatch.delenv(mc.SMOKE_ENV, raising=False)


def _printed(fn, *args, **kwargs):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        fn(*args, **kwargs)
    return out.getvalue()


def _old_ratio(est, se):
    """The rule before #1668: the rms over the finite errors, the sd over
    every finite estimate."""
    return float(np.sqrt(np.nanmean(se**2)) / est.std(ddof=1))


def test_the_ratio_is_over_the_replicates_that_report_an_error():
    # 100 replicates whose errors are exactly their spread, and three
    # runaway fits (estimate 1e3) that could not report an error
    rng = np.random.default_rng(3)
    est = rng.normal(5.0, 1.0, 100)
    est = 5.0 + (est - est.mean()) / est.std(ddof=1)  # sd 1 exactly
    se = np.ones(100)
    est = np.concatenate([est, [1e3, 1e3, 1e3]])
    se = np.concatenate([se, [np.nan] * 3])
    ratio, used = se_over_sd(est, se)
    assert used == 100
    assert ratio == pytest.approx(1.0, abs=1e-12)  # like for like
    # the old rule: the runaways enter the sd, not the rms
    assert _old_ratio(est, se) < 0.02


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
    lines = _printed(
        check_bias, est, 5.0, "one", standard_errors=se, slack=1e9
    ).splitlines()
    sd = np.delete(est[:, 0], 7).std(ddof=1)
    tol = 3 / math.sqrt(2 * 399) + 0.1
    assert lines[1] == (
        "one se / sd [0]: {:.4f} (target 1.0000, tolerance +/- {:.4f})"
    ).format(1.0 / sd, tol)
    assert lines[2] == (
        "one se / sd [0]: 1 of 400 replicates with no standard error, "
        "left out of the rms and the sd"
    )


def test_the_ratio_is_unchanged_where_every_error_is_reported():
    rng = np.random.default_rng(1)
    est = rng.normal(5.0, 1.0, size=(400, 2))
    se = np.full((400, 2), 1.0)
    out = _printed(check_bias, est, 5.0, "x", standard_errors=se)
    sd = est.std(axis=0, ddof=1)
    for k in range(2):
        assert f"x se / sd [{k}]: {1.0 / sd[k]:.4f}" in out
        assert _old_ratio(est[:, k], se[:, k]) == pytest.approx(1.0 / sd[k])
    assert "with no standard error" not in out


def test_a_wrong_standard_error_still_fails():
    rng = np.random.default_rng(2)
    est = rng.normal(5.0, 1.0, size=(400, 1))
    with pytest.raises(AssertionError, match="se / sd"):
        check_bias(est, 5.0, "x", standard_errors=np.full((400, 1), 3.0))


def test_too_few_standard_errors_fail():
    est = np.random.default_rng(4).normal(5.0, 1.0, size=(400, 1))
    se = np.full((400, 1), np.nan)
    se[0] = 1.0
    with pytest.raises(AssertionError, match="1 of 400 replicates with a"):
        check_bias(est, 5.0, "x", standard_errors=se)


def test_the_smoke_run_takes_the_same_replicates(monkeypatch):
    monkeypatch.setenv(mc.SMOKE_ENV, "1")
    rng = np.random.default_rng(5)
    est = rng.normal(5.0, 1.0, size=(20, 1))
    est = 5.0 + (est - est.mean()) / est.std(ddof=1)
    se = np.ones((20, 1))
    est[3, 0], se[3, 0] = 1e6, np.nan
    # the old rule's ratio is about 0, far outside the smoke band
    assert _old_ratio(est[:, 0], se[:, 0]) < 1e-4
    lines = _printed(check_bias, est, 5.0, "s", standard_errors=se, slack=1e9)
    ratio, used = se_over_sd(est[:, 0], se[:, 0])
    assert used == 19
    assert f"SMOKE s se / sd [0]: {ratio:.4f} (smoke band" in lines
    assert (
        "SMOKE s se / sd [0]: 1 of 20 replicates with no standard error"
        in lines
    )
    with pytest.raises(AssertionError, match="SMOKE s se / sd"):
        check_bias(est, 5.0, "s", standard_errors=se * 3.0, slack=1e9)
