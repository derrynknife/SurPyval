#!/usr/bin/env python3
"""The calibration studies' jobs: the full studies' groups (the weekly
run on ``main``, ``calibration-weekly.yml``), the smoke run's jobs (the
release run, ``actions.yml``'s ``calibration`` job), and which studies a
change touches.

Calibration reports; it does not gate releases (the maintainer's
decision of 15 December 2026; DECISIONS.md). The full studies run weekly
on ``main``, in ``GROUPS``: the studies under
``surpyval/tests/calibration``, the tests elsewhere that carry the
``calibration`` mark (``ELSEWHERE``, and the conformance suite's
likelihood-ratio sweeps), and the scenario cards. A red weekly run is a
finding to investigate, not a blocked release.

The release pull request runs every study as a smoke run
(``SURPYVAL_CALIBRATION_SMOKE=1``; ``surpyval/tests/calibration/
_montecarlo.py`` and its README): a few replicates each, failing only on
a grossly wrong result (an implementation bug), never on a statistical
shortfall. Its jobs (``smoke_jobs``) are fewer and larger than the full
groups: the studies that run their replicates on every core
(``workers="0"`` in a group) in a few jobs one study at a time, the
others in a few xdist jobs, the memory-heavy and slow-replicate studies
(``SMOKE_OWN``) in jobs of their own, and the tests elsewhere, the
sweeps and the scenario cards as in the full run. Every study runs in
every release run; there is no selection by change. The studies run by
hand in full (``BY_HAND``) are in the smoke run too.

A few calibration-marked tests elsewhere run in the weekly run only
(``WEEKLY_ONLY``, groups with ``weekly_only=True``): tests that take
longer than a release job allows and are not studies, so a smoke run
cannot shorten them. Every smoke job whose entry holds one deselects
it, and so does every full group but its own.

A study's code is

- its own file and the test modules it imports (``surpyval.tests...``);
- what it declares in ``MODULES``, a tuple of paths in the repository:
  the models it checks and the machinery they are built on. A path that
  ends in ``/`` is a directory and everything under it; one with ``*`` is
  a pattern for one level (``surpyval/univariate/parametric/_*.py``);
  any other is one file;
- what every study rests on (``SHARED``): a change there touches them all.

``since`` uses it to list the studies a change touches (to run those
locally, in full, before the weekly run does).
``surpyval/tests/test_calibration_plan.py`` checks that every study
declares its modules, that what it uses of the package (the classes and
functions it names, and their base classes) is inside them, and that
every calibration test runs in exactly one full group and in exactly one
smoke job, unless it is in ``WEEKLY_ONLY`` (no smoke job).

The full groups are chosen by the studies' measured times on the
runners, so that no job takes much over an hour where a study allows it;
each group's ``job_timeout`` (minutes) is about twice its time, and
``test_timeout`` (seconds, per test, pytest-timeout) about twice its
longest test's, at least 45 minutes. A group with ``workers="0"`` runs
without xdist: its studies run their replicates on every core themselves
(``process_pool``). Which group a test runs in changes no result: every
seed is per study. A study that cannot fit GitHub's six hours in one job
is to be sharded in the weekly run (the same seeds and design, its
replicates split over jobs and combined): a follow-up.

This file is CI configuration (it lives in ``.github/``): it uses only
the standard library, so the plan job needs no installation.

    python .github/calibration_plan.py all
    python .github/calibration_plan.py studies
    python .github/calibration_plan.py weekly-only
    python .github/calibration_plan.py smoke
    python .github/calibration_plan.py since BASE HEAD

``all`` prints every full group, ``studies`` those but the weekly-only
groups (the weekly run's, on ``main``), ``weekly-only`` the weekly-only
groups (the weekly run's, on ``dev``), ``smoke`` the smoke run's jobs, and
``since`` the full groups of the studies whose code changed between the
commits ``BASE`` and ``HEAD``, each as a GitHub Actions matrix (JSON) on
stdout, with the reasons on stderr.
"""

from __future__ import annotations

import ast
import fnmatch
import functools
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = "surpyval/tests/calibration"

#: What every study rests on: a change to any of these re-runs every
#: study. The data model and shared utilities, the parametric fitting
#: machinery (fitting, its inputs, likelihood-ratio and bootstrap bounds)
#: that most models are built on, the Monte Carlo rules, the test
#: configuration, and the dependencies.
SHARED: tuple[str, ...] = (
    "surpyval/__init__.py",
    "surpyval/_autograd_special.py",
    "surpyval/_bootstrap.py",
    "surpyval/_parameter_bounds.py",
    "surpyval/distribution.py",
    "surpyval/serialisation.py",
    "surpyval/utils/",
    "surpyval/univariate/__init__.py",
    "surpyval/univariate/information_criteria.py",
    "surpyval/univariate/parametric/__init__.py",
    "surpyval/univariate/parametric/_*.py",
    "surpyval/univariate/parametric/parametric.py",
    "surpyval/univariate/parametric/parametric_fitter.py",
    "surpyval/univariate/parametric/optimised_fit.py",
    "surpyval/univariate/parametric/fitters/",
    "surpyval/tests/__init__.py",
    "surpyval/tests/_suite.py",
    "surpyval/tests/conftest.py",
    "surpyval/tests/calibration/__init__.py",
    "surpyval/tests/calibration/_montecarlo.py",
    ".github/calibration_plan.py",
    ".github/workflows/actions.yml",
    ".github/workflows/calibration.yml",
    ".github/workflows/calibration-weekly.yml",
    "conftest.py",
    "pyproject.toml",
    "requirements_dev.txt",
)


def _c(name: str) -> str:
    return f"{CALIBRATION}/{name}"


@dataclass(frozen=True)
class Group:
    """One job of the calibration matrix.

    ``tests`` are files, or node ids (``file::test`` or
    ``file::test[case]``), relative to the repository. A file listed here
    runs without the node ids of it that other groups list.
    """

    name: str
    tests: tuple[str, ...]
    workers: str = "auto"
    job_timeout: int = 60
    test_timeout: int = 2700
    #: ``SURPYVAL_CALIBRATION_POOL``: the processes a study's pool may use.
    pool: str = ""
    #: Further pytest options (``-m calibration``, ``-k ...``).
    options: str = ""
    #: True: tests that read the same cached fits run on one worker (the
    #: root conftest's ``_shared_unit``).
    shares_fits: bool = False
    #: The code of tests outside ``surpyval/tests/calibration``, which
    #: declare no ``MODULES`` of their own.
    modules: tuple[str, ...] = ()
    #: True: in every selection, whatever changed (not a study).
    always: bool = False
    #: True: in the weekly run's full groups only, never in the release
    #: run's smoke jobs (its tests are ``WEEKLY_ONLY``).
    weekly_only: bool = False


#: The calibration-marked tests outside ``surpyval/tests/calibration``:
#: each file with the code it checks.
ELSEWHERE: dict[str, tuple[str, ...]] = {
    "surpyval/tests/bayes/test_accuracy.py": (
        "surpyval/bayes/",
        "surpyval/diagnostics/",
        "surpyval/univariate/parametric/distributions/weibull.py",
    ),
    "surpyval/tests/recurrent/test_prediction.py": ("surpyval/recurrent/",),
    "surpyval/tests/diagnostics/test_univariate.py": (
        "surpyval/diagnostics/",
        "surpyval/univariate/parametric/discrete_fitter.py",
        "surpyval/univariate/parametric/distributions/",
    ),
    "surpyval/tests/diagnostics/test_frailty.py": (
        "surpyval/datasets/",
        "surpyval/diagnostics/",
        "surpyval/univariate/parametric/distributions/exponential.py",
        "surpyval/univariate/parametric/distributions/gumbel.py",
        "surpyval/univariate/parametric/distributions/weibull.py",
        "surpyval/univariate/regression/",
    ),
    "surpyval/tests/univariate/joint/test_joint_laplace.py": (
        "surpyval/degradation/",
        "surpyval/univariate/joint/",
        "surpyval/univariate/parametric/distributions/weibull.py",
        "surpyval/univariate/regression/",
    ),
    "surpyval/tests/univariate/joint/test_joint_ph.py": (
        "surpyval/degradation/",
        "surpyval/univariate/joint/",
        "surpyval/univariate/parametric/distributions/lognormal.py",
        "surpyval/univariate/parametric/distributions/weibull.py",
        "surpyval/univariate/regression/",
    ),
    "surpyval/tests/univariate/joint/test_joint_spline.py": (
        "surpyval/degradation/",
        "surpyval/univariate/joint/",
        "surpyval/univariate/parametric/distributions/weibull.py",
    ),
    "surpyval/tests/univariate/joint/test_joint_integration.py": (
        "surpyval/degradation/",
        "surpyval/univariate/joint/",
        "surpyval/univariate/parametric/distributions/weibull.py",
    ),
    # One test, weekly only (WEEKLY_ONLY): the file's other tests are not
    # marked and run in every run.
    "surpyval/tests/univariate/joint/test_joint_bounds.py": (
        "surpyval/_likelihood_ratio/",
        "surpyval/degradation/",
        "surpyval/univariate/_lr_edge_start.py",
        "surpyval/univariate/joint/",
        "surpyval/univariate/parametric/distributions/weibull.py",
        "surpyval/univariate/regression/",
    ),
    # One test, weekly only (WEEKLY_ONLY), as above.
    "surpyval/tests/univariate/joint/test_joint_edge_bounds.py": (
        "surpyval/degradation/",
        "surpyval/univariate/joint/",
        "surpyval/univariate/parametric/distributions/weibull.py",
        "surpyval/univariate/regression/",
    ),
}

#: The calibration-marked tests that run in the weekly run only: no smoke
#: job runs them (each smoke job whose entry holds one deselects it) and
#: a group of their own (``weekly_only=True``) runs them in the full run.
#: They are not studies, so a smoke run cannot shorten them, and they run
#: past the release run's 40-minute limit a test on the hosted runners
#: (the maintainer's decision of 16 Dec 2026, DECISIONS.md). The reason
#: is #1837: since v0.33 the likelihood-ratio search makes full profile
#: solves at every step of its walk, which on these fits take minutes
#: each. The speed fix stays open after v0.33; when it lands they go back
#: to the release run.
#:
#: - The JointFrailty registry case's likelihood-ratio ``param_cb``
#:   (``Bound.nightly`` in conformance/registry_cases.py): the option
#:   sweep's five properties of that one (case, bound) pair share the
#:   same 72 bound calls (8 parameters, 3 levels, 3 sides; cached in the
#:   process, test_options.py), at least 1,906 s in all on one local
#:   thread, two calls over 300 s; never finished inside 40 minutes on a
#:   runner.
#: - A joint model's correlation held on its edge (``test_joint_bounds``):
#:   402 s, 499 s and over 2,400 s on three runners of one release run.
#: - A joint model's correlation held at -1 (``test_joint_edge_bounds``;
#:   added 17 Dec 2026, missed in the first pass, same mechanism): from
#:   431 s to 2,285 s on the hosted runners of three CI runs, and over
#:   2,400 s on one.
_JF_LR = "[JointFrailty-param_cb[lr]]"
WEEKLY_ONLY_JOINT_FRAILTY: tuple[str, ...] = tuple(
    f"surpyval/tests/conformance/test_options.py::{name}{_JF_LR}"
    for name in (
        "test_bounds_contain_the_estimate",
        "test_bounds_are_ordered_and_in_range",
        "test_one_sided_is_an_end_of_two_sided",
        "test_smaller_alpha_is_wider",
        "test_bound_and_on_values",
    )
)
WEEKLY_ONLY_JOINT_EDGE: tuple[str, ...] = (
    "surpyval/tests/univariate/joint/test_joint_bounds.py::"
    "test_a_parameter_held_on_its_edge_has_lr_bounds",
    "surpyval/tests/univariate/joint/test_joint_edge_bounds.py::"
    "test_a_correlation_held_at_minus_one",
)
#: - The censored-anywhere vine's one fit of four series
#:   (``test_coverage_vine_censored_anywhere.py``, not a study): 898 s on
#:   one local core (16 Dec 2026; 157 s to the maximum, the rest the
#:   Godambe standard errors), and about 1.3 times that since the
#:   quadrature locates each row's peak (17 Dec 2026): about 50 to 80
#:   minutes on a runner, past the release run's limit a test.
WEEKLY_ONLY_VINE_FIT: tuple[str, ...] = (
    "surpyval/tests/calibration/test_coverage_vine_censored_anywhere.py::"
    "test_the_fit_takes_rows_censored_in_two_series_away_from_the_ends",
)
WEEKLY_ONLY: tuple[str, ...] = (
    *WEEKLY_ONLY_JOINT_FRAILTY,
    *WEEKLY_ONLY_JOINT_EDGE,
    *WEEKLY_ONLY_VINE_FIT,
)

#: The likelihood-ratio option sweeps of the slow conformance families
#: (``Bound.nightly`` in the registry): the families they sweep, and the
#: suite that defines them.
SWEEP_MODULES: tuple[str, ...] = (
    "surpyval/tests/conformance/",
    "surpyval/univariate/parametric/distributions/",
    "surpyval/univariate/parametric/discrete_fitter.py",
)

# The times quoted are the 0.31 release run's (2 December 2026, run
# 46812779135), in minutes of the job (installation included) or of the
# test (pytest's --durations), on GitHub's four-core runners.
_NAMED: tuple[Group, ...] = (
    # 10 minutes. #617's bootstrap runs its replicates on every core.
    Group(
        "617-bootstrap",
        (
            _c(
                "test_coverage_regression.py::"
                "test_617_cb_bootstrap_coverage_at_an_extrapolated_use_"
                "condition"
            ),
        ),
        workers="0",
    ),
    # 3 minutes.
    Group(
        "likelihood-ratio",
        (_c("test_coverage_parametric.py::test_likelihood_ratio_coverage"),),
        workers="2",
    ),
    # The likelihood-ratio coverage of offset, LFP and ZI models runs
    # its replicates on every core: 10, 4 and 6 minutes.
    Group(
        "extra-parameters-offset",
        (
            _c(
                "test_coverage_extra_parameters.py::"
                "test_likelihood_ratio_coverage[offset]"
            ),
        ),
        workers="0",
    ),
    Group(
        "extra-parameters-edge",
        (
            _c(
                "test_coverage_extra_parameters.py::"
                "test_likelihood_ratio_coverage_on_the_edge"
            ),
        ),
        workers="0",
    ),
    Group(
        "extra-parameters-lfp-zi",
        (
            _c(
                "test_coverage_extra_parameters.py::"
                "test_likelihood_ratio_coverage[lfp]"
            ),
            _c(
                "test_coverage_extra_parameters.py::"
                "test_likelihood_ratio_coverage[zi]"
            ),
        ),
        workers="0",
    ),
    # The bootstrap coverage of LFP and ZI models (#286): 200 replicates
    # of 200 refits, every core, each in a group of its own. lfp_edge
    # 55 minutes, lfp 34, lognormal_lfp 20, zi 14.
    Group(
        "extra-parameters-bootstrap-lfp-edge",
        (
            _c(
                "test_coverage_extra_parameters.py::"
                "test_bootstrap_coverage[lfp_edge]"
            ),
        ),
        workers="0",
        test_timeout=6600,
        job_timeout=115,
    ),
    Group(
        "extra-parameters-bootstrap-zi",
        (
            _c(
                "test_coverage_extra_parameters.py::"
                "test_bootstrap_coverage[zi]"
            ),
        ),
        workers="0",
    ),
    Group(
        "extra-parameters-bootstrap-lfp",
        (
            _c(
                "test_coverage_extra_parameters.py::"
                "test_bootstrap_coverage[lfp]"
            ),
        ),
        workers="0",
        test_timeout=4000,
        job_timeout=70,
    ),
    Group(
        "extra-parameters-bootstrap-lognormal-lfp",
        (
            _c(
                "test_coverage_extra_parameters.py::"
                "test_bootstrap_coverage[lognormal_lfp]"
            ),
        ),
        workers="0",
    ),
    # The bootstrap coverage of the plain Weibull and LogNormal: three
    # designs a family, side by side on three workers. Weibull 52
    # minutes (each design 49 to 52), LogNormal 32.
    Group(
        "plain-bootstrap-weibull",
        tuple(
            _c(f"test_coverage_bootstrap.py::test_bootstrap_coverage[{c}]")
            for c in ("Weibull-30", "Weibull-100", "Weibull-300")
        ),
        workers="3",
        test_timeout=6300,
        job_timeout=110,
    ),
    Group(
        "plain-bootstrap-lognormal",
        tuple(
            _c(f"test_coverage_bootstrap.py::test_bootstrap_coverage[{c}]")
            for c in ("LogNormal-30", "LogNormal-100", "LogNormal-300")
        ),
        workers="3",
        test_timeout=3900,
        job_timeout=70,
    ),
    # The BCa interval (#1630): 1000 bootstrap refits a replicate and the
    # jackknife (n more), each design a group of its own.
    *(
        Group(
            f"plain-bca-{case.lower()}",
            (_c(f"test_coverage_bootstrap.py::test_bca_coverage[{case}]"),),
            workers="1",
            test_timeout=19800,
            job_timeout=355,
        )
        for case in (
            "Weibull-30",
            "Weibull-100",
            "Weibull-300",
            "LogNormal-30",
            "LogNormal-100",
            "LogNormal-300",
        )
    ),
    *(
        Group(
            f"extra-parameters-bca-{name.replace('_', '-')}",
            (
                _c(
                    "test_coverage_extra_parameters.py::"
                    f"test_bca_coverage[{name}]"
                ),
            ),
            workers="0",
            test_timeout=19800,
            job_timeout=355,
        )
        for name in ("lfp_edge", "lognormal_lfp")
    ),
    # 8 minutes.
    Group(
        "long-studies",
        (
            _c(
                "test_coverage_regression.py::"
                "test_583_cb_coverage_at_an_extrapolated_use_condition"
            ),
            _c("test_refit_registry.py::test_refit[Beta4]"),
            _c("test_coverage_degradation.py::test_two_stage_band_coverage"),
        ),
        workers="3",
    ),
    # 16 minutes.
    Group("copula", (_c("test_coverage_copula.py"),)),
    # The MCF's tests and intervals with few items: about 30 and 15
    # minutes on four local cores (25 Dec 2026), most of it the
    # permutation test of 30 items against 60; and the tests of two MCFs
    # with a terminal event, 7 minutes.
    Group(
        "mcf-few-items",
        (
            _c("test_coverage_mcf_diff.py"),
            _c("test_coverage_terminal_mcf_diff.py"),
            _c("test_coverage_mcf_few_items.py"),
        ),
        job_timeout=100,
    ),
    Group("copula-regression", (_c("test_coverage_copula_regression.py"),)),
    # 20 minutes.
    Group("refit", (_c("test_refit_registry.py"),)),
    # The Bayesian fits' simulation-based calibration: 5 minutes. Its
    # tests of the intervals of functions share the fits (``loadgroup``).
    Group(
        "bayes-sbc",
        (_c("test_sbc_bayes.py"),),
        shares_fits=True,
    ),
    # 11 minutes.
    Group(
        "joint-distributional",
        (
            _c("test_coverage_joint.py"),
            _c("test_coverage_distributional.py"),
        ),
    ),
    # 52 minutes in one group, of which the parametric competing-risks
    # studies 47, 28 and 19 minutes (one at a time on a worker each).
    # Their replicates now run on every core (process_pool), so those
    # have a group of their own without xdist: about 24 minutes (94
    # core-minutes on four), the others about 10.
    Group(
        "diagnostics-competing-risks",
        (_c("test_size_parametric_competing_risks_diagnostics.py"),),
        workers="0",
        test_timeout=3000,
        job_timeout=55,
    ),
    Group(
        "diagnostics-size",
        (
            _c("test_size_distributional_diagnostics.py"),
            _c("test_size_bayes_diagnostics.py"),
            _c("test_diagnose_aalen.py"),
            _c("test_coverage_first_failure.py"),
            _c("test_coverage_competing_risks_interval.py"),
        ),
        job_timeout=50,
    ),
    # 12 minutes; its replicates on every core.
    Group(
        "weights-bootstrap",
        (_c("test_coverage_weights.py::test_case_bootstrap_coverage"),),
        workers="0",
    ),
    # 10 minutes.
    Group(
        "weights-power",
        (_c("test_coverage_weights.py"), _c("test_size_power.py")),
    ),
    # The studies that run their replicates on every core themselves
    # (process_pool), without xdist. 13, 5, 5, 3 minutes.
    Group("panel-count", (_c("test_coverage_panel_count.py"),), workers="0"),
    # 17 minutes of the bootstrap study on one core, 1 of the others.
    Group("ghosh-lin", (_c("test_coverage_ghosh_lin.py"),), workers="0"),
    Group(
        "panel-count-causes",
        (_c("test_coverage_panel_count_causes.py"),),
        workers="0",
    ),
    Group(
        "panel-multistate",
        (
            _c("test_coverage_multistate_panel.py"),
            _c("test_coverage_multistate_parametric.py"),
        ),
        workers="0",
    ),
    # The hidden Markov (misclassification) panel model: 400 fits of 500
    # units on every core.
    Group(
        "panel-multistate-misclassification",
        (_c("test_coverage_multistate_panel_misclassification.py"),),
        workers="0",
    ),
    Group(
        "pool-cox",
        (
            _c("test_coverage_cox_mixed_effects.py"),
            _c("test_coverage_interval_cox.py"),
            _c("test_coverage_cox_coefficients.py"),
        ),
        workers="0",
    ),
    Group(
        "pool-multistate-landmark",
        (
            _c("test_coverage_semimarkov.py"),
            _c("test_coverage_multistate_cox.py"),
            _c("test_coverage_multistate_discrete.py"),
            _c("test_coverage_landmark.py"),
        ),
        workers="0",
    ),
    # The reset-clock Cox model's bootstrap bounds: 200 replicates of
    # 400 refits each, on every core (26 minutes on four, locally).
    Group(
        "multistate-cox-reset",
        (_c("test_coverage_multistate_cox_reset.py"),),
        workers="0",
    ),
    Group(
        "pool-cure-zi",
        (
            _c("test_coverage_pivotal.py"),
            _c("test_coverage_guaranteed.py"),
            _c("test_coverage_zero_inflated.py"),
            _c("test_coverage_mixture_cure.py"),
            _c("test_coverage_equivalence.py"),
            _c("test_coverage_service_ageing.py"),
            _c("test_coverage_life_summaries.py"),
            _c("test_coverage_cause_rates.py"),
        ),
        workers="0",
    ),
    # 51 minutes in one group: the recovery study 29.5 minutes, the two
    # size studies 15 and 6. Its pool takes every core, one study at a
    # time, so the recovery study has a group of its own. It has since
    # taken 59.7 minutes (6 Dec 2026) and 117 on the weekly run of 19 Dec
    # 2026, so its budget is twice that.
    Group(
        "pool-joint-frailty",
        (_c("test_coverage_joint_frailty.py::" "test_recovery_and_coverage"),),
        workers="0",
        test_timeout=14100,
        job_timeout=245,
    ),
    Group(
        "pool-joint-frailty-size",
        (_c("test_coverage_joint_frailty.py"),),
        workers="0",
    ),
    # The joint model with a weight on its accumulated exposure: two
    # studies of 200 fits, each fit fitted twice. 65 minutes with one
    # study a worker (the exponential weight's 64, the window's 36); the
    # replicates now run on every core (process_pool), so without
    # xdist: about 25 minutes (100 core-minutes on four).
    Group(
        "joint-weight",
        (_c("test_coverage_joint_weight.py"),),
        workers="0",
        test_timeout=3000,
        job_timeout=70,
    ),
    # 7 and 14 minutes.
    Group("joint-causes", (_c("test_coverage_joint_causes.py"),)),
    Group("joint-lag", (_c("test_coverage_joint_lag.py"),)),
    # The link-selection studies run their replicates on every core
    # (process_pool), so without xdist; 74 minutes in one group: the
    # cumulative link 49, the slope 12.5 and the value 11.5.
    Group(
        "joint-links-cumulative",
        (
            _c(
                "test_link_selection_joint.py::"
                "test_the_comparison_picks_the_true_link[cumulative]"
            ),
        ),
        workers="0",
        test_timeout=5700,
        job_timeout=100,
    ),
    Group(
        "joint-links",
        (_c("test_link_selection_joint.py"),),
        workers="0",
    ),
    # The censored Gaussian of three series (30 minutes of the group's
    # 37) and the Cox NPMLE lost their workers when four ran at once on
    # the 0.29 release run (memory, it seems): each runs on fewer.
    Group(
        "copula-nd",
        (_c("test_coverage_copula_nd.py"),),
        workers="2",
        test_timeout=3600,
        job_timeout=75,
    ),
    # One study of 76 minutes.
    Group(
        "cox-npmle",
        (_c("test_coverage_cox_npmle.py"),),
        workers="1",
        test_timeout=9000,
        job_timeout=155,
    ),
    # 46 minutes on four local cores, the nested frailties' coverage 45 of
    # them beside the others (26 Dec 2026), so twice that.
    Group(
        "growth-frailty",
        (
            _c("test_change_point_size.py"),
            _c("test_coverage_change_point.py"),
            _c("test_coverage_growth_answers.py"),
            _c("test_coverage_nested_frailty.py"),
            _c("test_coverage_next_failure_bounds.py"),
            _c("test_coverage_shared_frailty.py"),
            _c("test_infinite_count_size.py"),
        ),
        test_timeout=5400,
        job_timeout=100,
    ),
    # Two tests, 61 minutes in all on one worker of a busy machine.
    Group(
        "cause-frailty",
        (_c("test_coverage_cause_frailty.py"),),
        workers="2",
        test_timeout=5400,
        job_timeout=100,
    ),
    Group(
        "relative-survival-metrics",
        (
            _c("test_coverage_relative_survival.py"),
            _c("test_metric_bias.py"),
            _c("test_coverage_frailty_curves.py"),
        ),
    ),
    # 13 minutes.
    Group(
        "new-pool-families",
        (
            _c("test_coverage_generalized_gamma.py"),
            _c("test_coverage_cured_share.py"),
            _c("test_coverage_promotion_time_cure.py"),
            _c("test_coverage_laplace_frailty.py"),
        ),
        workers="0",
    ),
    # The Gompertz, InverseGaussian and GeneralizedF bounds: 118 minutes
    # in one group, of which the GeneralizedF's likelihood-ratio study
    # 82 and its Wald study 32 (the others' four, 2.5). The first took
    # 157 on the weekly run of 19 Dec 2026, so its budget is twice that.
    Group(
        "new-families-generalized-f-lr",
        (
            _c(
                "test_coverage_new_families.py::"
                "test_likelihood_ratio_coverage[GeneralizedF]"
            ),
        ),
        workers="0",
        test_timeout=18900,
        job_timeout=325,
    ),
    Group(
        "new-families",
        (_c("test_coverage_new_families.py"),),
        workers="0",
        test_timeout=4200,
        job_timeout=75,
    ),
    # 31 minutes.
    Group(
        "new-pool-joint",
        (
            _c("test_coverage_joint_cif.py"),
            _c("test_coverage_joint_unknown_modes.py"),
        ),
        workers="0",
        job_timeout=65,
    ),
    # The panel multi-state studies: 133 minutes in one group, of which
    # the regression's reset clock 89 (just inside the 90-minute limit
    # per test), the parametric model's reset clock 25, the regression's
    # forward clock 14 and the rest 5. So the regression's reset clock
    # has a group of its own. On the weekly run of 19 Dec 2026 the others
    # took 70, the parametric model's reset clock 44 of them.
    Group(
        "multistate-panel-regression-reset",
        (
            _c(
                "test_coverage_multistate_panel_regression.py::"
                "test_recovery_and_coverage[reset]"
            ),
        ),
        workers="0",
        test_timeout=10800,
        job_timeout=185,
    ),
    # The bootstraps of the semi-parametric regressions' curves: 43 minutes
    # on four local cores (26 Dec 2026).
    Group(
        "resampled-curves",
        (_c("test_coverage_resampled_curves.py"),),
        workers="0",
        test_timeout=7200,
        job_timeout=150,
    ),
    # The bounds on a transition's parameters: 55 minutes on four local
    # cores (26 Dec 2026).
    Group(
        "multistate-parameters",
        (_c("test_coverage_multistate_parameters.py"),),
        workers="0",
        test_timeout=5400,
        job_timeout=120,
    ),
    Group(
        "new-pool-multistate",
        (
            _c("test_coverage_multistate_interval.py"),
            _c("test_coverage_multistate_panel_parametric.py"),
            _c("test_coverage_multistate_panel_regression.py"),
        ),
        workers="0",
        test_timeout=5400,
        job_timeout=140,
    ),
    # The Laplace and simulation-based calibration of the Bayesian fits:
    # 68 minutes on two workers in one group, of which the gauge study
    # 45, the renewal studies 61 (four of 12 to 19) and the rest about
    # 30, so three groups. The gauge study's repetitions now run on
    # every core (process_pool), without xdist: about 12 minutes.
    Group(
        "new-bayes-gauge",
        (_c("test_sbc_process_bayes_gauge.py"),),
        workers="0",
        job_timeout=50,
    ),
    Group(
        "new-bayes-renewal",
        (_c("test_sbc_renewal_bayes.py"),),
        workers="2",
        test_timeout=3000,
        job_timeout=75,
    ),
    Group(
        "new-bayes",
        (
            _c("test_coverage_laplace.py"),
            _c("test_coverage_laplace_regression.py"),
            _c("test_coverage_mixture_cure_bayes.py"),
            _c("test_sbc_competing_risks_bayes.py"),
            _c("test_sbc_process_bayes.py"),
            _c("test_sbc_pymc_pooling.py"),
            _c("test_sbc_recurrent_bayes.py"),
        ),
        workers="2",
        # (the tests of one scenario share its fits)
        shares_fits=True,
        # (the intervals of functions add about 20 minutes on a runner)
        job_timeout=80,
    ),
    # The default bounds people read most, every replicate on every core
    # (process_pool), so without xdist: 25 minutes on four local cores (26
    # Dec 2026), and every function of twelve regressions 29.
    Group(
        "everyday-bounds",
        (
            _c("test_coverage_everyday_curves.py"),
            _c("test_coverage_degradation_processes.py"),
            _c("test_coverage_degradation_life.py"),
        ),
        workers="0",
        job_timeout=75,
    ),
    Group(
        "regression-functions",
        (_c("test_coverage_regression_functions.py"),),
        workers="0",
        test_timeout=3600,
        job_timeout=175,
    ),
    # The additive hazards likelihood-ratio bounds: 22 minutes for the
    # Gompertz baseline and 24 for the others, on four local cores (26 Dec
    # 2026).
    Group(
        "additive-hazards-lr-gompertz",
        tuple(
            _c(
                "test_coverage_additive_hazards_lr.py::"
                f"test_an_effect_that_adds_hazard[Gompertz-{n}]"
            )
            for n in (200, 40)
        ),
        workers="0",
        test_timeout=6000,
        job_timeout=150,
    ),
    Group(
        "additive-hazards-lr",
        (_c("test_coverage_additive_hazards_lr.py"),),
        workers="0",
        test_timeout=6000,
        job_timeout=150,
    ),
    # The Bayesian fits made from a likelihood region (the panel
    # multi-state models' and the software reliability models'): 79 minutes
    # of tests, the longest 35 (25 Dec 2026, four local cores).
    Group(
        "new-bayes-region",
        (_c("test_sbc_region_bayes.py"),),
        workers="2",
        test_timeout=6000,
        job_timeout=120,
    ),
    # The Bayesian fit of a fleet of degradation paths.
    Group(
        "degradation-bayes",
        (_c("test_coverage_degradation_bayes.py"),),
        workers="0",
        test_timeout=3000,
        job_timeout=75,
    ),
    # The other studies new in 0.30: 66 minutes on two workers in one
    # group, of which a joint model's spread at 0 33 minutes and the
    # copulas of several series' recovery 20 and 17, so three groups.
    Group(
        "new-other-joint",
        (
            _c("test_joint_correlation_edge.py"),
            _c("test_joint_spread_at_zero.py"),
            _c("test_joint_tiny_spread.py"),
        ),
        workers="2",
        test_timeout=4200,
        job_timeout=75,
    ),
    Group(
        "new-other-copula",
        (
            _c("test_recovery_copula_nd_censored.py"),
            _c("test_recovery_copula_nd_truncated.py"),
            _c("test_coverage_vine_censored.py"),
        ),
        workers="2",
        job_timeout=55,
    ),
    # A vine censored in any series (0.34): a quadrature in every row
    # censored away from the vine's ends. The study took 102 minutes on
    # the weekly run of 19 Dec 2026; its one fit of four series is weekly
    # only, in a group of its own (WEEKLY_ONLY).
    Group(
        "new-vine-anywhere",
        (_c("test_coverage_vine_censored_anywhere.py"),),
        workers="1",
        test_timeout=16800,
        job_timeout=290,
    ),
    Group(
        "new-other",
        (
            _c("test_bias_bivariate_estimators.py"),
            _c("test_coverage_cox_aalen.py"),
            _c("test_coverage_cox_sampled.py"),
            _c("test_coverage_curve_quantiles.py"),
            _c("test_coverage_dabrowska.py"),
            _c("test_coverage_discrete_growth.py"),
            _c("test_coverage_maturity_projection.py"),
            _c("test_coverage_rank_aft.py"),
        ),
        workers="2",
        job_timeout=50,
    ),
    # Every bound of the plain parametric families, by every method
    # (test_coverage_plain_families.py): each study runs its replicates
    # on every core, so without xdist. Not yet timed on a runner: on
    # three local cores (5 December 2026) the Wald studies and the
    # probability models took 48 minutes (the longest study 5), the
    # likelihood-ratio studies 95 (the longest 10) and the bootstrap
    # studies 62 (the Uniform's 33, the Normal's 13).
    Group(
        "plain-families-wald",
        (_c("test_coverage_plain_families.py"),),
        workers="0",
        job_timeout=100,
    ),
    Group(
        "plain-families-lr",
        (
            _c(
                "test_coverage_plain_families.py::"
                "test_likelihood_ratio_coverage"
            ),
        ),
        workers="0",
        job_timeout=190,
    ),
    Group(
        "plain-families-bootstrap",
        (_c("test_coverage_plain_families.py::test_bootstrap_coverage"),),
        workers="0",
        test_timeout=4200,
        job_timeout=125,
    ),
    # The BCa interval of the designs above whose percentile interval is
    # outside the rule (#1630): 1000 refits a replicate and the jackknife.
    Group(
        "plain-families-bca",
        (_c("test_coverage_plain_families.py::test_bca_coverage"),),
        workers="0",
        test_timeout=19800,
        job_timeout=355,
    ),
    # The Gamma's and LogNormal's bounds the study above leaves out
    # (test_coverage_gamma_lognormal.py), a family and method a group;
    # each study runs its replicates on every core. Not yet timed on a
    # runner: on three local cores (6 December 2026) the groups took
    # 116 minutes (the longest study 40), 49 (18), 115 (55) and 65 (34).
    Group(
        "gamma-lognormal-lr-gamma",
        tuple(
            _c(
                "test_coverage_gamma_lognormal.py::"
                f"test_likelihood_ratio_coverage[Gamma-{data}]"
            )
            for data in ("complete", "right", "interval", "truncated")
        ),
        workers="0",
        test_timeout=4900,
        job_timeout=230,
    ),
    Group(
        "gamma-lognormal-lr-lognormal",
        tuple(
            _c(
                "test_coverage_gamma_lognormal.py::"
                f"test_likelihood_ratio_coverage[LogNormal-{data}]"
            )
            for data in ("complete", "right", "interval", "truncated")
        ),
        workers="0",
        job_timeout=100,
    ),
    Group(
        "gamma-lognormal-bootstrap-gamma",
        tuple(
            _c(
                "test_coverage_gamma_lognormal.py::"
                f"test_bootstrap_coverage[Gamma-{data}]"
            )
            for data in ("complete", "right", "truncated")
        ),
        workers="0",
        test_timeout=6600,
        job_timeout=230,
    ),
    Group(
        "gamma-lognormal-bootstrap-lognormal",
        tuple(
            _c(
                "test_coverage_gamma_lognormal.py::"
                f"test_bootstrap_coverage[LogNormal-{data}]"
            )
            for data in ("complete", "right", "truncated")
        ),
        workers="0",
        test_timeout=4200,
        job_timeout=140,
    ),
    # The panel multi-state model with a way back, in a design that fits
    # a runner (#1599): 60 fits of 600 units, four at a time, each about
    # 10 minutes and under 2 GB measured locally: about 2.5 hours. Not
    # yet timed on a runner, so the limits are near GitHub's six hours.
    Group(
        "panel-multistate-cycles",
        (_c("test_coverage_multistate_panel_cycles_identified.py"),),
        workers="0",
        pool="4",
        test_timeout=20700,
        job_timeout=355,
    ),
    # The calibration-marked tests elsewhere in the suite, which no job
    # ran before: 13 tests, of which 12 passed in 100 minutes on one busy
    # local core (2 December 2026), the four-dimension joint fleet's still
    # running then. Not yet timed on a runner, so the limits are wide.
    Group(
        "marked-elsewhere",
        tuple(ELSEWHERE),
        options="-m calibration",
        job_timeout=180,
        test_timeout=7200,
    ),
    # The weekly-only tests (WEEKLY_ONLY), each set in a group of its own
    # without xdist, so that the JointFrailty bound's five tests share
    # one process's cache (the first computes the 72 bounds). Not yet
    # timed on a runner: neither has finished there inside 40 minutes
    # (#1837), so the limits are near GitHub's six hours.
    Group(
        "weekly-joint-frailty-lr",
        WEEKLY_ONLY_JOINT_FRAILTY,
        workers="0",
        test_timeout=20700,
        job_timeout=355,
        modules=(*SWEEP_MODULES, "surpyval/recurrent/"),
        weekly_only=True,
    ),
    Group(
        "weekly-joint-edge-lr",
        # The two joint edge tests one after the other: about 7 to 80
        # minutes together on the runners' times so far (each up to
        # about 40), well inside the job's 355.
        WEEKLY_ONLY_JOINT_EDGE,
        workers="0",
        test_timeout=20700,
        job_timeout=355,
        weekly_only=True,
    ),
    Group(
        "weekly-vine-anywhere-fit",
        WEEKLY_ONLY_VINE_FIT,
        workers="0",
        test_timeout=20700,
        job_timeout=355,
        weekly_only=True,
    ),
    # The likelihood-ratio sweeps of the slow conformance families, in
    # three groups of about equal time: 11, 10 and 19 minutes. A case's
    # tests share its bounds, so they go to one worker: the second took 44
    # to 47 minutes of the 60 on the runners before, and took 15 minutes
    # so and 7 with it on four local cores (25 Dec 2026).
    Group(
        "sweeps-lognormal-offset",
        ("surpyval/tests/conformance",),
        options="-m calibration -k 'LogNormal and offset'",
        modules=SWEEP_MODULES,
        shares_fits=True,
    ),
    Group(
        "sweeps-expoweibull",
        ("surpyval/tests/conformance",),
        options="-m calibration -k ExpoWeibull",
        modules=SWEEP_MODULES,
        shares_fits=True,
    ),
    Group(
        "sweeps-rest",
        ("surpyval/tests/conformance",),
        options=(
            "-m calibration -k 'not ExpoWeibull and not (LogNormal and "
            "offset)'"
        ),
        modules=SWEEP_MODULES,
        shares_fits=True,
    ),
    # The simultaneous bands of the non-parametric estimates (#1640), out
    # of "rest" since the equal precision value's precision fix: the
    # two-sided equal precision coverage 55 minutes, the one-sided
    # Hall-Wellner coverage 6, the critical-value cells 13 s to 2 minutes
    # each (10 Dec 2026, on four workers of a shared four-core machine,
    # not a runner). The one-sided equal precision coverage, by hand
    # until #1677's speed-up, takes under a minute since #2125.
    # The bootstrap band's coverage (#1640 part 3): about 6 minutes for
    # each of its two sample sizes, estimated from 0.15 s a band.
    Group(
        "nonparametric-bands",
        (
            _c("test_coverage_nonparametric.py::test_band_coverage"),
            _c("test_coverage_nonparametric.py::test_band_critical_value"),
            _c(
                "test_coverage_nonparametric.py::"
                "test_one_sided_band_critical_value"
            ),
            _c(
                "test_coverage_nonparametric.py::"
                "test_one_sided_band_coverage"
            ),
            _c("test_coverage_nonparametric.py::test_bootstrap_band_coverage"),
        ),
        test_timeout=6600,
        job_timeout=120,
    ),
    # The practitioner scenario cards: not studies, seconds in all; in
    # every selection.
    Group("scenarios", ("surpyval/tests/scenarios",), always=True),
)


def study_files(root: Path = ROOT) -> list[str]:
    """Every calibration study file, relative to the repository."""
    return sorted(
        p.relative_to(root).as_posix()
        for p in (root / CALIBRATION).glob("test_*.py")
    )


def _file(test: str) -> str:
    return test.split("::")[0]


def _holds(entry: str, test: str) -> bool:
    """Whether a file or directory entry holds a node id's test."""
    if "::" in entry:
        return False
    return _file(test) == entry or _file(test).startswith(entry + "/")


#: Studies no hosted runner can run, or a failed design kept as it was
#: beside the one that replaced it, so in no group: they are run by hand
#: (``python -m pytest --run-calibration <file>`` on a machine large
#: enough) and are a known gap of the release run (DECISIONS.md, 7 Dec
#: 2026). The panel multi-state model with a way back (bound 3), its
#: first design (``N = 150``): it did not fit a runner (each fit took over
#: 25 minutes and 5 to 7 GB then; 383 s and 2.6 GB on one thread on 9
#: Dec 2026, DECISIONS.md) and it fails (ill -> dead not identified),
#: so it is kept as it was and run by hand only (DECISIONS.md, 10 Dec
#: 2026). The design that replaces it in the release run is the
#: ``panel-multistate-cycles`` group. A joint model of several markers
#: with failure modes: 200 fits of the full model in one test, stopped at
#: its limit in every hosted run (at 150 and 300 minutes on the 0.30
#: release runs, at 345 on the weekly run of 19 Dec 2026); a round of
#: four fits takes 6 to 9 minutes on a runner, so the 200 take 5 to 8
#: hours of a job that GitHub stops at six. A node id here is deselected
#: from its file's group.
BY_HAND: tuple[str, ...] = (
    _c("test_coverage_multistate_panel_cycles.py"),
    _c("test_coverage_joint_marker_causes.py"),
)


#: Every study not named above, with the files above that are split by
#: test: 59 minutes on four local cores (26 Dec 2026), and stopped at 50
#: on the weekly run of 19 Dec 2026, so twice that.
REST = Group(
    "rest",
    (
        _c("test_coverage_regression.py"),
        _c("test_coverage_parametric.py"),
        _c("test_coverage_degradation.py"),
        _c("test_coverage_nonparametric.py"),
        *(
            f
            for f in study_files()
            if f not in {_file(t) for g in _NAMED for t in g.tests}
            and f not in BY_HAND
        ),
    ),
    job_timeout=120,
    # (the Laplace families' tests of one scenario share its fits)
    shares_fits=True,
)

GROUPS: tuple[Group, ...] = (*_NAMED, REST)


@functools.cache
def declared_modules(path: str, root: Path = ROOT) -> tuple[str, ...]:
    """The ``MODULES`` a study file declares (a tuple of strings)."""
    tree = ast.parse((root / path).read_text(), filename=path)
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if any(
            isinstance(t, ast.Name) and t.id == "MODULES" for t in node.targets
        ):
            value = ast.literal_eval(node.value)
            if not (
                isinstance(value, tuple)
                and value
                and all(isinstance(v, str) for v in value)
            ):
                raise ValueError(
                    f"{path}: MODULES must be a non-empty tuple of paths"
                )
            return value
    raise ValueError(
        f"{path} declares no MODULES: add a tuple of the paths of the "
        "code it checks (see .github/calibration_plan.py)"
    )


@functools.cache
def imported_tests(path: str, root: Path = ROOT) -> set[str]:
    """The test modules (``surpyval.tests...``) a file imports, and theirs,
    as paths."""
    out: set[str] = set()
    todo = [path]
    while todo:
        tree = ast.parse((root / todo.pop()).read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
                names += [f"{node.module}.{a.name}" for a in node.names]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            for name in names:
                if not name.startswith("surpyval.tests"):
                    continue
                base = name.replace(".", "/")
                for candidate in (f"{base}.py", f"{base}/__init__.py"):
                    if (root / candidate).is_file() and candidate not in out:
                        out.add(candidate)
                        todo.append(candidate)
    return out


def matches(path: str, pattern: str) -> bool:
    """Whether a repository path is covered by a ``MODULES`` pattern."""
    if pattern.endswith("/"):
        return path.startswith(pattern)
    if "*" in pattern:
        parts, want = path.split("/"), pattern.split("/")
        return len(parts) == len(want) and all(
            fnmatch.fnmatchcase(p, w) for p, w in zip(parts, want)
        )
    return path == pattern


def code_of(group: Group, test: str, root: Path = ROOT) -> tuple[str, ...]:
    """The patterns whose change re-runs a group's entry."""
    path = _file(test)
    own = (path + "/") if (root / path).is_dir() else path
    if path in ELSEWHERE:
        declared = ELSEWHERE[path]
    elif path.startswith(CALIBRATION + "/"):
        declared = declared_modules(path, root)
    else:
        declared = group.modules
    imported = imported_tests(path, root) if (root / path).is_file() else ()
    return (own, *declared, *sorted(imported))


def _deselected(group: Group, test: str) -> list[str]:
    """The node ids under a file or directory entry that other groups, or
    no group (``BY_HAND``), run."""
    return [
        other_test
        for other_test in (
            *(
                t
                for other in GROUPS
                if other is not group
                for t in other.tests
            ),
            *BY_HAND,
        )
        if "::" in other_test and _holds(test, other_test)
    ]


def _quote(test: str) -> str:
    return "'" + test + "'" if "::" in test or "[" in test else test


def job(group: Group, tests: tuple[str, ...]) -> dict[str, str | int]:
    """A group's matrix entry, running ``tests`` of it."""
    args = [_quote(t) for t in tests]
    for test in tests:
        args += [f"--deselect {_quote(d)}" for d in _deselected(group, test)]
    if group.options:
        args.append(group.options)
    if group.shares_fits:
        args.append("--dist loadgroup")
    return {
        "group": group.name,
        "workers": group.workers,
        "args": " ".join(args),
        "test_timeout": group.test_timeout,
        "job_timeout": group.job_timeout,
        "pool": group.pool,
    }


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True
    ).stdout


def changed_files(base: str, head: str, root: Path = ROOT) -> list[str]:
    """The paths that differ between two commits. ``pyproject.toml`` is
    left out when only its version changed, as it does for each release,
    which changes no result."""
    out = _git(root, "diff", "--name-only", base, head).splitlines()
    if "pyproject.toml" in out:
        diff = _git(root, "diff", "-U0", base, head, "--", "pyproject.toml")
        lines = [
            line
            for line in diff.splitlines()
            if line[:1] in "+-" and line[:3] not in ("+++", "---")
        ]
        if all(line[1:].startswith("version = ") for line in lines):
            out.remove("pyproject.toml")
    return [line for line in out if line]


def _unowned(changed: list[str], root: Path) -> list[str]:
    """The changed package files that no study declares or uses, and
    that are not shared: what they change no study would check."""
    patterns = {*SHARED}
    for group in GROUPS:
        for test in group.tests:
            patterns.update(code_of(group, test, root))
    return [
        p
        for p in changed
        if p.startswith("surpyval/")
        and not p.startswith("surpyval/tests/")
        and not any(matches(p, q) for q in patterns)
    ]


def plan(
    changed: list[str] | None, root: Path = ROOT
) -> tuple[list[dict[str, str | int]], list[str]]:
    """The matrix's jobs and the reasons, for every study (``changed`` is
    None) or for those whose code is among the ``changed`` paths. A
    change to shared code, or to a package file no study declares,
    chooses every study."""
    if changed is not None:
        unowned = _unowned(changed, root)
        if unowned:
            jobs = [job(g, g.tests) for g in GROUPS]
            return jobs, [
                f"every study: {unowned[0]} is in no study's code "
                f"({len(unowned)} such files)"
            ]
    if changed is None:
        jobs = [job(g, g.tests) for g in GROUPS]
        return jobs, [f"every study: {len(jobs)} groups"]
    shared = sorted({p for p in changed for s in SHARED if matches(p, s)})
    reasons: list[str] = []
    jobs = []
    for group in GROUPS:
        if group.always:
            jobs.append(job(group, group.tests))
            reasons.append(f"{group.name}: in every selection")
            continue
        keep = []
        for test in group.tests:
            if shared:
                keep.append(test)
                reasons.append(f"{group.name}: {test}: {shared[0]} (shared)")
                continue
            hits = [
                p
                for p in changed
                for pattern in code_of(group, test, root)
                if matches(p, pattern)
            ]
            if hits:
                keep.append(test)
                reasons.append(f"{group.name}: {test}: {hits[0]}")
        if keep:
            jobs.append(job(group, tuple(keep)))
    return jobs, reasons


# -- the smoke run (the release run) -----------------------------------------

#: The smoke run's studies with a job of their own: the memory-heavy
#: (their full groups' worker limits) and those whose single replicate
#: takes minutes, so that their smoke run is at least one replicate's
#: time on a runner. Limits about twice the expected time.
SMOKE_OWN: tuple[Group, ...] = (
    # Run by hand in full (BY_HAND). 4 fits (smoke=4), one round of the
    # pool: 6 to 9 minutes on a runner.
    Group(
        "smoke-joint-marker-causes",
        (_c("test_coverage_joint_marker_causes.py"),),
        workers="0",
        job_timeout=60,
        test_timeout=3000,
    ),
    # Fits of about 12 minutes on a runner (60 in 3 hours, four at a
    # time, 14 Dec 2026), four at a time: about 30 minutes with the
    # pool's start-up, estimated.
    Group(
        "smoke-panel-multistate-cycles-identified",
        (_c("test_coverage_multistate_panel_cycles_identified.py"),),
        workers="0",
        pool="4",
        job_timeout=90,
        test_timeout=4800,
    ),
    # Run by hand in full (BY_HAND): fits of about 6.5 minutes and
    # 2.6 GB locally on one thread (9 Dec 2026); not yet timed on a
    # runner.
    Group(
        "smoke-panel-multistate-cycles",
        (_c("test_coverage_multistate_panel_cycles.py"),),
        workers="0",
        pool="4",
        job_timeout=90,
        test_timeout=4800,
    ),
    # The refit registry: every registered model refitted (about 13
    # minutes in a smoke run, estimated).
    Group(
        "smoke-refit",
        (_c("test_refit_registry.py"),),
        job_timeout=40,
        test_timeout=1800,
    ),
    # The bootstrap and BCa coverage of the plain Weibull and LogNormal:
    # 1000 refits and a jackknife a BCa replicate (about 12 minutes,
    # estimated).
    Group(
        "smoke-bootstrap",
        (_c("test_coverage_bootstrap.py"),),
        workers="3",
        job_timeout=40,
        test_timeout=1800,
    ),
    # The link selection of the joint model: two fits a replicate, on
    # every core.
    Group(
        "smoke-joint-links",
        (_c("test_link_selection_joint.py"),),
        workers="0",
        job_timeout=40,
        test_timeout=1800,
    ),
    # Two fits, the same in a smoke run as in full: 19 to 29 minutes on a
    # runner beside other tests (24 and 25 Dec 2026), of the 40 that a
    # shared job allows a test, and it held up that job when it started
    # last (55 of 60 minutes locally, 26 Dec 2026).
    Group(
        "smoke-joint-spread",
        (_c("test_joint_spread_at_zero.py"),),
        workers="0",
        job_timeout=75,
        test_timeout=4200,
    ),
    # A vine censored in any series: the study's 20 smoke replicates,
    # 254 s on one local core (16 Dec 2026), so 11 to 17 minutes on a
    # runner; its one fit of four series is weekly only (WEEKLY_ONLY).
    Group(
        "smoke-vine-anywhere",
        (_c("test_coverage_vine_censored_anywhere.py"),),
        workers="1",
        job_timeout=45,
        test_timeout=2400,
    ),
    # Memory: their full groups run them on two workers and one.
    Group(
        "smoke-memory",
        (_c("test_coverage_copula_nd.py"), _c("test_coverage_cox_npmle.py")),
        workers="1",
        job_timeout=60,
        test_timeout=2400,
    ),
)

#: The studies that run their replicates on every core themselves are
#: spread over this many jobs, one study at a time; the others over
#: ``SMOKE_XDIST_JOBS`` jobs on xdist workers.
SMOKE_POOL_JOBS = 4
SMOKE_XDIST_JOBS = 2
#: The limits of those jobs (minutes; seconds a test). Generous until the
#: first release run on the runners gives the smoke times; then about
#: twice those.
SMOKE_JOB_TIMEOUT = 60
SMOKE_TEST_TIMEOUT = 2400


def _weight(path: str) -> float:
    """A study file's share of the full run's time, estimated from its
    groups' limits (each about twice the group's time) split over their
    entries: a smoke run's time is roughly in proportion."""
    return sum(
        g.job_timeout / len(g.tests)
        for g in GROUPS
        for t in g.tests
        if _file(t) == path
    ) or float(REST.job_timeout)


def _balanced(files: list[str], count: int) -> list[list[str]]:
    """``files`` in ``count`` buckets of about equal estimated time: the
    heaviest first, each into the lightest bucket so far (ties to the
    first), each bucket in file order."""
    buckets: list[list[str]] = [[] for _ in range(count)]
    load = [0.0] * count
    for f in sorted(files, key=lambda f: (-_weight(f), f)):
        k = load.index(min(load))
        buckets[k].append(f)
        load[k] += _weight(f)
    return [sorted(b) for b in buckets]


def smoke_groups() -> tuple[Group, ...]:
    """The smoke run's jobs, as groups: every study file whole (nothing
    deselected, the studies run by hand included), and the tests
    elsewhere, the sweeps and the scenario cards as their full groups
    run them, without the weekly-only groups (``WEEKLY_ONLY``)."""
    own = {_file(t) for g in SMOKE_OWN for t in g.tests}
    pooled: list[str] = []
    xdist: list[str] = []
    for f in (*study_files(), *(_file(t) for t in BY_HAND)):
        if f in own or f in pooled or f in xdist:
            continue
        on_every_core = any(
            g.workers == "0" and _file(t) == f for g in GROUPS for t in g.tests
        )
        (pooled if on_every_core else xdist).append(f)
    out = list(SMOKE_OWN)
    for name, files, count, workers in (
        ("smoke-pool", pooled, SMOKE_POOL_JOBS, "0"),
        ("smoke-xdist", xdist, SMOKE_XDIST_JOBS, "auto"),
    ):
        for k, bucket in enumerate(_balanced(files, count)):
            out.append(
                Group(
                    f"{name}-{k + 1}",
                    tuple(bucket),
                    workers=workers,
                    job_timeout=SMOKE_JOB_TIMEOUT,
                    test_timeout=SMOKE_TEST_TIMEOUT,
                )
            )
    # The tests outside the studies' folder: as in the full run.
    for g in GROUPS:
        if g.weekly_only:
            continue
        if any(t.startswith(CALIBRATION + "/") for t in g.tests):
            continue
        out.append(
            Group(
                g.name,
                g.tests,
                workers=g.workers,
                job_timeout=min(g.job_timeout, 60),
                test_timeout=min(g.test_timeout, 2400),
                pool=g.pool,
                options=g.options,
                shares_fits=g.shares_fits,
                modules=g.modules,
                always=g.always,
            )
        )
    return tuple(out)


def smoke_jobs() -> list[dict[str, str | int]]:
    """The smoke run's matrix entries (``smoke_groups``). An entry that
    holds a weekly-only test deselects it."""
    out: list[dict[str, str | int]] = []
    for group in smoke_groups():
        args = [_quote(t) for t in group.tests]
        for test in group.tests:
            args += [
                f"--deselect {_quote(w)}"
                for w in WEEKLY_ONLY
                if _holds(test, w)
            ]
        if group.options:
            args.append(group.options)
        if group.shares_fits:
            args.append("--dist loadgroup")
        out.append(
            {
                "group": group.name,
                "workers": group.workers,
                "args": " ".join(args),
                "test_timeout": group.test_timeout,
                "job_timeout": group.job_timeout,
                "pool": group.pool,
            }
        )
    return out


def weekly_split() -> (
    tuple[list[dict[str, str | int]], list[dict[str, str | int]]]
):
    """The weekly run's two halves of ``all``: the studies (every group
    but the weekly-only ones), run on ``main`` so that
    docs/Coverage.rst reports the released code, and the weekly-only
    groups (``WEEKLY_ONLY``: correctness tests, not studies), run on
    ``dev`` so that they run before a release (the maintainer's decision
    of 18 December 2026; DECISIONS.md)."""
    studies = [job(g, g.tests) for g in GROUPS if not g.weekly_only]
    weekly = [job(g, g.tests) for g in GROUPS if g.weekly_only]
    return studies, weekly


def main(argv: list[str]) -> None:
    if argv == ["all"]:
        jobs, reasons = plan(None)
    elif argv == ["studies"]:
        jobs = weekly_split()[0]
        reasons = [f"every study, no weekly-only group: {len(jobs)} groups"]
    elif argv == ["weekly-only"]:
        jobs = weekly_split()[1]
        reasons = [f"the weekly-only groups: {len(jobs)} groups"]
    elif argv == ["smoke"]:
        jobs = smoke_jobs()
        reasons = [f"every study, as a smoke run: {len(jobs)} jobs"]
    elif argv[:1] == ["since"] and len(argv) == 3:
        jobs, reasons = plan(changed_files(argv[1], argv[2]))
    else:
        sys.exit(
            "usage: calibration_plan.py all | studies | weekly-only | smoke"
            " | since BASE HEAD"
        )
    for reason in reasons:
        print(reason, file=sys.stderr)
    print(json.dumps({"include": jobs}))


if __name__ == "__main__":
    main(sys.argv[1:])
