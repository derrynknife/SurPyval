#!/usr/bin/env python3
"""Which calibration studies a run of ``.github/workflows/calibration.yml``
runs, in which groups.

Every calibration study (``surpyval/tests/calibration``, and the tests
elsewhere that carry the ``calibration`` mark) runs in the weekly run on
``dev`` (``calibration-weekly.yml``). The release run (``actions.yml``)
re-runs only the studies whose code changed since the commit the latest
weekly run tested, and needs that weekly run to have passed, recently
(the maintainer's decision of 2 December 2026; DECISIONS.md). A study's
code is

- its own file and the test modules it imports (``surpyval.tests...``);
- what it declares in ``MODULES``, a tuple of paths in the repository:
  the models it checks and the machinery they are built on. A path that
  ends in ``/`` is a directory and everything under it; one with ``*`` is
  a pattern for one level (``surpyval/univariate/parametric/_*.py``);
  any other is one file;
- what every study rests on (``SHARED``): a change there re-runs them all.

``surpyval/tests/test_calibration_plan.py`` checks that every study
declares its modules, that what it uses of the package (the classes and
functions it names, and their base classes) is inside them, and that
every calibration test runs in exactly one group.

The groups are chosen by the studies' measured times on the runners, so
that no job takes much over an hour; each group's ``job_timeout``
(minutes) is about twice its time, and ``test_timeout`` (seconds, per
test, pytest-timeout) about twice its longest test's, at least 45
minutes. A group with ``workers="0"`` runs without xdist: its studies run
their replicates on every core themselves (``process_pool``). Which group
a test runs in changes no result: every seed is per study.

This file is CI configuration (it lives in ``.github/``): it uses only
the standard library, so the plan job needs no installation, and a change
to it alone, as to the workflows, needs only the changed jobs run again
(see "What counts as a pass" in docs/Contributing.rst).

    python .github/calibration_plan.py all
    python .github/calibration_plan.py since BASE HEAD

``all`` prints every group, ``since`` the groups of the studies whose code
changed between the commits ``BASE`` (the one the weekly run tested) and
``HEAD``, both as a GitHub Actions matrix (JSON) on stdout, with the
reasons on stderr.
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
    #: The code of tests outside ``surpyval/tests/calibration``, which
    #: declare no ``MODULES`` of their own.
    modules: tuple[str, ...] = ()
    #: False: weekly only (too long for the release run); it gates a
    #: release through the weekly run.
    release: bool = True
    #: True: in every release run, whatever changed (not a study).
    always: bool = False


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
}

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
    # 20 minutes.
    Group("refit", (_c("test_refit_registry.py"),)),
    # The Bayesian fits' simulation-based calibration: 5 minutes.
    Group("bayes-sbc", (_c("test_sbc_bayes.py"),)),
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
    Group(
        "panel-multistate",
        (
            _c("test_coverage_multistate_panel.py"),
            _c("test_coverage_multistate_parametric.py"),
        ),
        workers="0",
    ),
    Group(
        "pool-cox",
        (
            _c("test_coverage_cox_mixed_effects.py"),
            _c("test_coverage_interval_cox.py"),
        ),
        workers="0",
    ),
    Group(
        "pool-multistate-landmark",
        (
            _c("test_coverage_semimarkov.py"),
            _c("test_coverage_multistate_cox.py"),
            _c("test_coverage_landmark.py"),
        ),
        workers="0",
    ),
    Group(
        "pool-cure-zi",
        (
            _c("test_coverage_pivotal.py"),
            _c("test_coverage_zero_inflated.py"),
            _c("test_coverage_mixture_cure.py"),
            _c("test_coverage_equivalence.py"),
        ),
        workers="0",
    ),
    # 51 minutes in one group: the recovery study 29.5 minutes, the two
    # size studies 15 and 6. Its pool takes every core, one study at a
    # time, so the recovery study has a group of its own.
    Group(
        "pool-joint-frailty",
        (_c("test_coverage_joint_frailty.py::" "test_recovery_and_coverage"),),
        workers="0",
        test_timeout=3600,
        job_timeout=65,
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
    # 11 minutes, and 1.
    Group(
        "growth-frailty",
        (
            _c("test_change_point_size.py"),
            _c("test_coverage_growth_answers.py"),
            _c("test_coverage_shared_frailty.py"),
        ),
    ),
    Group(
        "relative-survival-metrics",
        (
            _c("test_coverage_relative_survival.py"),
            _c("test_metric_bias.py"),
        ),
    ),
    # 13 minutes.
    Group(
        "new-pool-families",
        (
            _c("test_coverage_generalized_gamma.py"),
            _c("test_coverage_promotion_time_cure.py"),
            _c("test_coverage_laplace_frailty.py"),
        ),
        workers="0",
    ),
    # The Gompertz, InverseGaussian and GeneralizedF bounds: 118 minutes
    # in one group, of which the GeneralizedF's likelihood-ratio study
    # 82 and its Wald study 32 (the others' four, 2.5).
    Group(
        "new-families-generalized-f-lr",
        (
            _c(
                "test_coverage_new_families.py::"
                "test_likelihood_ratio_coverage[GeneralizedF]"
            ),
        ),
        workers="0",
        test_timeout=10200,
        job_timeout=175,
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
    # has a group of its own.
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
    Group(
        "new-pool-multistate",
        (
            _c("test_coverage_multistate_interval.py"),
            _c("test_coverage_multistate_panel_parametric.py"),
            _c("test_coverage_multistate_panel_regression.py"),
        ),
        workers="0",
        test_timeout=3000,
        job_timeout=90,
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
        job_timeout=50,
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
    Group(
        "new-other",
        (
            _c("test_bias_bivariate_estimators.py"),
            _c("test_coverage_cox_aalen.py"),
            _c("test_coverage_dabrowska.py"),
            _c("test_coverage_discrete_growth.py"),
            _c("test_coverage_maturity_projection.py"),
            _c("test_coverage_rank_aft.py"),
        ),
        workers="2",
        job_timeout=50,
    ),
    # Weekly only: too long or too large for the release run, so they
    # gate a release through the weekly run (the maintainer's decisions
    # of 28 November and 2 December 2026).
    # A joint model of several markers with failure modes: 200 fits of
    # the full model on every core of one worker, over five hours on the
    # 0.30 release runs; GitHub's limit for a job is six.
    Group(
        "joint-marker-causes",
        (_c("test_coverage_joint_marker_causes.py"),),
        workers="1",
        test_timeout=20700,
        job_timeout=355,
        release=False,
    ),
    # The panel multi-state model with a way back (bound 3): each fit
    # takes minutes and over 5 GB, so four at once stopped the runner
    # (16 GB) on the 0.30 release run; here two at once (the replicates'
    # results do not depend on it).
    Group(
        "multistate-panel-cycles",
        (_c("test_coverage_multistate_panel_cycles.py"),),
        workers="0",
        pool="2",
        test_timeout=20700,
        job_timeout=355,
        release=False,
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
    # The likelihood-ratio sweeps of the slow conformance families, in
    # three groups of about equal time: 11, 10 and 19 minutes.
    Group(
        "sweeps-lognormal-offset",
        ("surpyval/tests/conformance",),
        options="-m calibration -k 'LogNormal and offset'",
        modules=SWEEP_MODULES,
    ),
    Group(
        "sweeps-expoweibull",
        ("surpyval/tests/conformance",),
        options="-m calibration -k ExpoWeibull",
        modules=SWEEP_MODULES,
    ),
    Group(
        "sweeps-rest",
        ("surpyval/tests/conformance",),
        options=(
            "-m calibration -k 'not ExpoWeibull and not (LogNormal and "
            "offset)'"
        ),
        modules=SWEEP_MODULES,
    ),
    # The practitioner scenario cards: not studies, seconds in all; in
    # every run.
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


#: Every study not named above (14 minutes on the 0.31 release run), with
#: the files above that are split by test.
REST = Group(
    "rest",
    (
        _c("test_coverage_regression.py"),
        _c("test_coverage_parametric.py"),
        _c("test_coverage_degradation.py"),
        *(
            f
            for f in study_files()
            if f not in {_file(t) for g in _NAMED for t in g.tests}
        ),
    ),
    job_timeout=50,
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
    """The node ids of a file entry that other groups run."""
    if "::" in test:
        return []
    return [
        other_test
        for other in GROUPS
        if other is not group
        for other_test in other.tests
        if "::" in other_test and _file(other_test) == test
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


def plan(
    changed: list[str] | None, root: Path = ROOT
) -> tuple[list[dict[str, str | int]], list[str]]:
    """The matrix's jobs and the reasons, for every study (``changed`` is
    None) or for those whose code is among the ``changed`` paths."""
    if changed is None:
        jobs = [job(g, g.tests) for g in GROUPS]
        return jobs, [f"every study: {len(jobs)} groups"]
    shared = sorted({p for p in changed for s in SHARED if matches(p, s)})
    reasons: list[str] = []
    jobs = []
    for group in GROUPS:
        if not group.release:
            reasons.append(f"{group.name}: weekly only")
            continue
        if group.always:
            jobs.append(job(group, group.tests))
            reasons.append(f"{group.name}: in every release run")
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


def main(argv: list[str]) -> None:
    if argv[:1] == ["all"] and len(argv) == 1:
        changed = None
    elif argv[:1] == ["since"] and len(argv) == 3:
        changed = changed_files(argv[1], argv[2])
    else:
        sys.exit("usage: calibration_plan.py all | since BASE HEAD")
    jobs, reasons = plan(changed)
    for reason in reasons:
        print(reason, file=sys.stderr)
    print(json.dumps({"include": jobs}))


if __name__ == "__main__":
    main(sys.argv[1:])
