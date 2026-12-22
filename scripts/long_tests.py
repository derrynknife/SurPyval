#!/usr/bin/env python3
"""Write the list of long tests that the release run runs on 3.12 only.

The release run runs the whole suite on Python 3.12, and on 3.11 and 3.13
every test but the long ones (``--skip-listed .github/long_tests.txt``)
and a sample of the conformance suite (``--conformance-sample``); the
weekly run runs the whole suite on 3.11 and 3.13 (DECISIONS.md, 17 Dec
2026). A test is long when its recorded time (``.github/test_durations.json``,
the mean over the interpreters) is over ``LIMIT`` seconds. The
conformance suite is left out of the list: its sample is chosen by case,
so that every model meets every conformance test on every interpreter.
The tests in ``NEVER_SKIP`` are left out too, however long they are.

Regenerate the list with the recorded times, and commit both:

    python scripts/long_tests.py > .github/long_tests.txt

``surpyval/tests/test_long_tests.py`` checks that the committed list is
what this script writes from the committed times.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DURATIONS = ROOT / ".github" / "test_durations.json"
#: Seconds over which a test is long.
LIMIT = 60.0
CONFORMANCE = "surpyval/tests/conformance/"
_PARAMETRIC = "surpyval/tests/univariate/parametric/"
_REGRESSION = "surpyval/tests/univariate/regression/"
#: Tests that failed on 3.11 or 3.13 in a run in which they did not fail
#: on 3.12 (the runs and causes: DECISIONS.md, 19 Dec 2026). They are
#: never listed, whatever their recorded time, so they run on 3.11 and
#: 3.13 wherever the list is used. Add a test when that happens again; a
#: conformance test needs no entry.
NEVER_SKIP = (
    "surpyval/tests/bayes/test_royston_parmar_bayes.py"
    "::test_the_unit_of_time_does_not_change_the_posterior[1000.0]",
    "surpyval/tests/recurrent/test_restoration_inference.py"
    "::test_ara_and_ari_test_rho",
    "surpyval/tests/test_no_finite_maximum.py"
    "::test_a_noise_free_gamma_process_with_stress_warns",
    "surpyval/tests/univariate/joint/test_joint_extensions.py"
    "::test_a_search_that_reaches_a_correlation_of_one_finds_the_maximum"
    "[0]",
    "surpyval/tests/univariate/joint/test_joint_extensions.py"
    "::test_a_search_that_reaches_a_correlation_of_one_finds_the_maximum"
    "[60]",
    _PARAMETRIC + "test_likelihood_ratio_edges.py"
    "::test_601_quantile_bounds_are_the_extremes_down_the_valley",
    _PARAMETRIC + "test_likelihood_ratio_precision.py"
    "::test_an_expo_weibull_beta_root_the_doubles_lost_is_rejected",
    _PARAMETRIC + "test_likelihood_ratio_precision.py"
    "::test_the_expo_weibull_beta_profile_at_50_digits_is_independent",
    _PARAMETRIC + "test_mixture_model.py"
    "::test_560_truncated_fit_is_a_verified_maximum[right]",
    _PARAMETRIC + "test_mixture_model.py"
    "::test_with_params_keeps_dist_and_m_and_reads_the_covariance_order",
    _REGRESSION + "test_exact_information.py"
    "::test_frailty_variance_at_its_limit_falls_back[GammaFrailty]",
    _REGRESSION + "test_exact_information.py"
    "::test_standard_errors_match_the_numerical_ones[NormalAH]",
    _REGRESSION + "test_mixture_cure.py"
    "::test_rossi_cure_at_its_limit_warns_and_refuses_wald_bounds"
    "[LogLogistic]",
    _REGRESSION + "test_no_maximum.py"
    "::test_a_runaway_has_its_profile_read[WeibullPH]",
    _REGRESSION + "test_no_maximum.py"
    "::test_cox_warns_on_monotone_likelihood",
    _REGRESSION + "test_penalised.py::test_counts_equal_repetition",
    _REGRESSION + "test_penalised.py"
    "::test_stratified_penalty_scale_is_over_every_stratum",
    "surpyval/tests/univariate/test_equivalence.py"
    "::test_recovers_k_with_every_distribution[dist3]",
    "surpyval/tests/univariate/test_pooled_rate.py"
    "::test_mle_matches_scipy_beta_binomial",
)

HEADER = """\
# The long tests: the release run runs them on Python 3.12 only; 3.11 and
# 3.13 run them weekly (DECISIONS.md, 17 Dec 2026). Written by
# scripts/long_tests.py from .github/test_durations.json (over {limit:g} s,
# conformance tests and the script's NEVER_SKIP left out); do not edit by
# hand.
# {count} tests, {hours:.1f} hours of recorded time.
"""


def long_tests(durations: dict[str, float]) -> list[str]:
    return sorted(
        nodeid
        for nodeid, seconds in durations.items()
        if seconds > LIMIT
        and not nodeid.startswith(CONFORMANCE)
        and nodeid not in NEVER_SKIP
    )


def render(durations: dict[str, float]) -> str:
    ids = long_tests(durations)
    hours = sum(durations[i] for i in ids) / 3600
    head = HEADER.format(limit=LIMIT, count=len(ids), hours=hours)
    return head + "".join(f"{i}\n" for i in ids)


def main() -> None:
    with open(DURATIONS) as f:
        durations = json.load(f)
    sys.stdout.write(render(durations))


if __name__ == "__main__":
    main()
