"""Suite-wide fixtures: doctest number comparison, and opt-in gating.

The first half of this file makes the ``--doctest-modules`` run compare
the numbers in an example's output as numbers rather than as text; see
the comment above ``RTOL``. The rest is the opt-in gating below.

Five groups are skipped unless asked for. Four because they are
expensive and none guards a regression that the default run would miss
quickly, and one (``torch``, last below) because it needs a library
SurPyval does not install:

``ml``
    The survival tree and forest tests (``surpyval.ml``). They fit hundreds of
    small Weibulls per test and take 97 of the suite's ~180 seconds --
    over half the runtime for 85 of its 2000-odd tests.

``invariants``
    The combinatorial fit-invariant sweep. It is a wide net rather than
    a targeted regression test, so it belongs in a deliberate run rather
    than in every edit-test cycle.

``calibration``
    The simulation studies under ``surpyval/tests/calibration``: coverage
    of confidence intervals, test size and power, estimator bias. They
    check that the answers are statistically right rather than that the
    code runs, and take hours. They run in full weekly on ``main``, as a
    smoke run (``--calibration-smoke``: a few replicates each, failing
    only on a grossly wrong result) in the release pull request's run
    (see ``.github/calibration_plan.py`` and
    ``surpyval/tests/calibration/README.md``), and when asked for with
    ``--run-calibration``. A test
    elsewhere joins them by carrying the ``calibration`` mark: the
    likelihood-ratio option sweeps of the slow families
    (conformance/registry.py, ``Bound.nightly``), and the files listed in
    the plan's ``ELSEWHERE``. Those in the plan's ``WEEKLY_ONLY`` run in
    the weekly run only, not in the release run's smoke jobs.

``scenarios``
    The practitioner scenario cards under ``surpyval/tests/scenarios``:
    end-to-end studies a reliability engineer would run (field data from
    a maintenance system, an accelerated life test, a warranty forecast,
    a growth test ...), each with data simulated from a known truth. A
    card checks that the package recovers the truth and answers the
    study's questions; what it cannot yet answer is a strict xfail led
    by its issue. Seconds in all, but end to end rather than unit by
    unit; they run in the release pull request's full run (on 3.12) and
    when asked for with ``--run-scenarios``.

``torch``
    The tests of the torch helpers under ``surpyval/tests/torch``. PyTorch
    is not a dependency of SurPyval nor in ``requirements_dev.txt``, so
    they run only in the release run's ``torch`` job, which installs it,
    and when asked for with ``--run-torch`` where it is installed (they
    skip where it is not). Not running them by default keeps a local run
    the same whether or not PyTorch happens to be installed.

Continuous integration passes ``--run-ml`` everywhere, and
``--run-calibration`` and ``--run-scenarios`` on 3.12. The invariant
sweep is deliberately *not* run there: it is a net for exploring, cast
deliberately when the fitting paths are being worked on, and three and a
half minutes across three Python versions buys little when its
assertions hold. Run it
locally after touching a likelihood, an initialiser or an optimiser.

Marks are applied by path so the test modules themselves stay free of
suite-management boilerplate. The flags are registered here; the marks
and the skipping are in ``surpyval/tests/conftest.py``, which ships with
the package, so that the suite installed from a wheel (where this file is
not) skips the same groups by default (#661).

This lives at the repository root rather than beside the tests because
``pytest_addoption`` is only honoured in *initial* conftest files -- the
rootdir's, and those in directories named as arguments. The CI
invocation selects with ``--ignore`` and passes no path, so a conftest
under ``surpyval/tests`` is loaded too late to register the flags and
the run dies on "unrecognized arguments".
"""

import doctest
import faulthandler
import json
import os
import re
import statistics
import sys
import threading
import zlib
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Numeric comparison for the ``--doctest-modules`` run
# ---------------------------------------------------------------------------
# The comparison itself, and why, is in ``surpyval/tests/_suite.py``,
# which ships with the package; it is installed on doctest here.
from surpyval.tests._suite import (  # noqa: E402
    _NUMBER,
    OPT_IN,
    _numerically_equal,
)

_text_check_output = doctest.OutputChecker.check_output


def _check_output(self, want, got, optionflags):
    if _text_check_output(self, want, got, optionflags):
        return True
    return _numerically_equal(want, got)


# Patched on the base class rather than installed as a checker: pytest
# builds its own ``LiteralsOutputChecker`` subclass and calls up to this
# method, so overriding here survives both plain ``doctest`` and pytest,
# and does not depend on pytest's internals.
_patched = _check_output
doctest.OutputChecker.check_output = _patched  # type: ignore[method-assign]


def _forced_check_output(self, want, got, optionflags):
    """As above, but the numeric path is the *only* path.

    The fallback normally runs only when an example's output has
    actually drifted, which on any one machine is a handful of them. A
    gap in it -- the ``<BLANKLINE>`` markers it did not strip, say --
    therefore stays invisible locally and surfaces in CI, on whichever
    Python happens to compute a different last digit.

    Under ``--doctest-force-numeric`` every example whose output
    contains a number is compared numerically instead, so the fallback
    is exercised against all 229 of them rather than against today's
    accidental few. Outputs with no numbers keep the text comparison;
    there is nothing in them for this to compare. Nor does an output
    that elides part of itself with ``...`` under ``ELLIPSIS`` (an
    error's message cut short): the numbers in the elided part cannot be
    paired with the ones expected.
    """
    elided = optionflags & doctest.ELLIPSIS and "..." in want
    if not _NUMBER.search(want) or elided:
        return _text_check_output(self, want, got, optionflags)
    return _numerically_equal(want, got)


def pytest_addoption(parser):
    for _, (flag, description, _path) in OPT_IN.items():
        parser.addoption(
            flag,
            action="store_true",
            default=False,
            help=f"run the {description} (skipped by default)",
        )
    parser.addoption(
        "--shard",
        default=None,
        metavar="K/N",
        help=(
            "run only the K-th of N parts of the collected tests (1-based), "
            "chosen by a hash of each test's id; CI splits each "
            "interpreter's run into parts that run at once; balanced by "
            "the recorded test times when --shard-durations names a file"
        ),
    )
    parser.addoption(
        "--shard-durations",
        default=None,
        metavar="PATH",
        help=(
            "a JSON file of recorded test times (seconds by test id, as "
            "--store-durations writes); with --shard, the parts are "
            "balanced by these times instead of split by hash. A missing "
            "file falls back to the hash split"
        ),
    )
    parser.addoption(
        "--store-durations",
        default=None,
        metavar="PATH",
        help=(
            "write each test's time (setup, call and teardown, in "
            "seconds) to this JSON file at the end of the run"
        ),
    )
    parser.addoption(
        "--skip-listed",
        default=None,
        metavar="PATH",
        help=(
            "deselect the tests whose ids are listed in this file, one a "
            "line (# starts a comment); the release run's 3.11 and 3.13 "
            "jobs skip the long tests (ci/long_tests.txt), which 3.12 "
            "runs. A missing file is an error"
        ),
    )
    parser.addoption(
        "--conformance-sample",
        action="store_true",
        default=False,
        help=(
            "in surpyval/tests/conformance, keep one parametrisation of "
            "each test per registered case (the one whose id has the "
            "smallest CRC-32, and the first not marked slow where that "
            "one is), so every model meets every conformance "
            "test; the release run's 3.11 and 3.13 jobs run this "
            "sample, and 3.12 the whole suite"
        ),
    )
    parser.addoption(
        "--quicker-than",
        type=float,
        default=None,
        metavar="SECONDS",
        help=(
            "deselect the tests whose recorded time in the "
            "--shard-durations file is this long or longer; those that "
            "share what they compute are kept or left out together, by "
            "their time in all. A test with no recorded time always runs: "
            "it is new. A push to dev runs the tests under 2 seconds this "
            "way. Without a file of times this is an error"
        ),
    )
    parser.addoption(
        "--calibration-smoke",
        action="store_true",
        default=False,
        help=(
            "run the calibration studies as smoke runs: a few replicates "
            "each, failing only on a grossly wrong result (sets "
            "SURPYVAL_CALIBRATION_SMOKE=1; see "
            "surpyval/tests/calibration/_montecarlo.py)"
        ),
    )
    parser.addoption(
        "--hang-limit",
        type=float,
        default=None,
        metavar="SECONDS",
        help=(
            "stop the process when one test (setup, call and teardown) "
            "runs this long, after writing the test's id and every "
            "thread's stack to stderr; works when the test holds the GIL "
            "and under xdist (see _watch_for_a_hang). Replaces "
            "faulthandler_timeout, which it cannot be given with"
        ),
    )
    parser.addoption(
        "--doctest-force-numeric",
        action="store_true",
        default=False,
        help=(
            "compare every doctest example's numbers numerically, not "
            "only those whose text has drifted; exercises the fallback "
            "against all of them"
        ),
    )


#: The environment variables that set a BLAS or OpenMP pool's size; one
#: set by the person running the tests is left as they set it.
BLAS_THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
)


def _pin_blas_in_xdist_worker(config):
    """One BLAS thread in each pytest-xdist worker, as CI runs.

    With ``-n``, every worker's BLAS would start a thread per core: four
    workers on four cores ran about sixteen threads, which made a
    likelihood-ratio bound about four times slower (1.06 s against
    0.25 s for one Weibull bound), and the thread count can change a
    sum's last bits between a local run and CI. A run without ``-n`` is
    left alone (one process may use every core), as is a pool size the
    person running the tests set. ``threadpoolctl`` limits the pools at
    run time, after numpy has loaded; without it nothing changes.
    """
    if not hasattr(config, "workerinput"):
        return
    if any(os.environ.get(name) for name in BLAS_THREAD_VARIABLES):
        return
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return
    # Kept on the config so the limit holds for the worker's whole run.
    config._blas_limits = threadpool_limits(limits=1)


def pytest_configure(config):
    if config.getoption("--calibration-smoke"):
        # Before collection: the studies read it when they are imported.
        # Set in every process (xdist workers configure too), and
        # inherited by the studies' own process pools.
        from surpyval.tests.calibration._montecarlo import SMOKE_ENV

        os.environ[SMOKE_ENV] = "1"
    if config.getoption("--doctest-force-numeric"):
        doctest.OutputChecker.check_output = _forced_check_output
    _pin_blas_in_xdist_worker(config)
    _open_hang_stream(config)


# ``--hang-limit``: a test stuck past the limit names itself and stops its
# process. pytest-timeout's thread method cannot do this alone: its
# timer thread needs the GIL, so a test stuck in C code that holds it
# (scipy's expm on a huge matrix, #1836) is never stopped, and under
# xdist its report goes to the worker's stdout, which execnet sends to
# /dev/null, so even a test it does stop is not named in the log (the
# 0.33 release run's part 6 lost two tests that way). faulthandler's
# watchdog is a C thread that needs no GIL; it writes every thread's
# stack to a copy of stderr taken here (before a test's output capture
# redirects fd 2; a worker's stderr is the run's) and exits. A Python
# timer writes the test's id first when it can get the GIL; xdist then
# reports the crashed worker's test as failed and replaces the worker.
_HANG_GRACE = 5.0
_hang_stream = None


def _open_hang_stream(config):
    global _hang_stream
    if not config.getoption("--hang-limit"):
        return
    if config.getini("faulthandler_timeout"):
        # (one faulthandler timer per process: pytest's would replace it)
        raise pytest.UsageError(
            "--hang-limit replaces faulthandler_timeout: give one of them"
        )
    _hang_stream = os.fdopen(os.dup(sys.__stderr__.fileno()), "w")


def _name_the_stuck_test(nodeid, limit):
    _hang_stream.write(
        f"\n+++ {nodeid} has run for {limit:g} s (--hang-limit); every "
        f"thread's stack follows and the process stops +++\n"
    )
    _hang_stream.flush()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    limit = item.config.getoption("--hang-limit")
    if not limit or _hang_stream is None:
        return (yield)
    name = threading.Timer(limit, _name_the_stuck_test, (item.nodeid, limit))
    name.daemon = True
    name.start()
    faulthandler.dump_traceback_later(
        limit + _HANG_GRACE, exit=True, file=_hang_stream
    )
    try:
        return (yield)
    finally:
        faulthandler.cancel_dump_traceback_later()
        name.cancel()


def _read_durations(path):
    """The recorded test times in ``path``, or ``None`` with no file."""
    if not path or not Path(path).is_file():
        return None
    with open(path) as f:
        durations = json.load(f)
    if not isinstance(durations, dict):
        raise pytest.UsageError(
            f"--shard-durations {path}: give a JSON object of seconds by "
            "test id, as --store-durations writes"
        )
    return {k: float(v) for k, v in durations.items()}


def _unit_seconds(nodeids, durations, units):
    """Each unit's recorded time: the sum of its tests' times.

    A test with no recorded time (one added since the file was recorded)
    counts as the mean recorded time. (The median, used before, is a few
    milliseconds, as most tests are quick, so new tests counted as
    nothing: on the 0.33 release run a part given thousands of new tests,
    among them slow likelihood-ratio bounds, ran past its job's limit.)
    """
    default = statistics.fmean(durations.values()) if durations else 1.0
    seconds: dict = {}
    # (in a fixed order: a sum's last bit, and so the placing, would
    # otherwise depend on the process's string hashing)
    for i in sorted(set(nodeids)):
        u = units.get(i, i)
        seconds[u] = seconds.get(u, 0.0) + durations.get(i, default)
    return seconds


#: A unit recorded at this many seconds or more runs at the start of its
#: part (``_slowest_first``).
FIRST_SECONDS = 60.0


def _slowest_first(nodeids, durations, units):
    """``nodeids`` in the order a part runs them: the units recorded at
    :data:`FIRST_SECONDS` or more first, longest first (ties by unit),
    then the rest in their collected order.

    A test of many minutes that starts near the end of a part holds the
    whole part (one ran for 40 minutes after the rest of its part had
    finished); started first, it runs while the other workers take the
    quick tests. Only the slow units move, so a module's quick tests keep
    their order (and their module's fixtures are set up once)."""
    seconds = _unit_seconds(nodeids, durations, units)
    slow = sorted(
        (u for u, t in seconds.items() if t >= FIRST_SECONDS),
        key=lambda u: (-seconds[u], u),
    )
    rank = {u: r for r, u in enumerate(slow)}
    last = len(slow)
    order = {i: k for k, i in enumerate(nodeids)}
    return sorted(
        nodeids,
        key=lambda i: (rank.get(units.get(i, i), last), order[i]),
    )


def _balanced_parts(nodeids, durations, n, units=None):
    """Each test's part (0-based) out of ``n``, balanced by time.

    ``units`` maps a test id to the unit it is placed with
    (``_shared_unit``); a unit's tests go to one part, and its time is the
    sum of theirs. A test not in ``units`` is a unit of its own. The
    longest units are placed first, each in the part with the least time
    so far (ties to the lower part). A test with no recorded time (a new
    one) counts as the mean recorded time (``_unit_seconds``). The order
    depends only on the ids and the times, so every xdist worker and the
    controller agree on the parts."""
    units = units or {}
    seconds = _unit_seconds(nodeids, durations, units)
    timed = sorted(
        ((t, u) for u, t in seconds.items()), key=lambda t: (-t[0], t[1])
    )
    load = [0.0] * n
    part_of_unit = {}
    for t, u in timed:
        k = min(range(n), key=lambda j: (load[j], j))
        part_of_unit[u] = k
        load[k] += t
    return {i: part_of_unit[units.get(i, i)] for i in set(nodeids)}


# Modules whose parametrised tests share what they compute by parameter:
# every test of one parametrize id is one unit.
SHARED_BY_PARAMETER = (
    # The option sweeps' property tests of one (case, bound) pair read
    # the bounds cached in the process.
    "surpyval/tests/conformance/test_options.py",
    # The models, each fitted the first time a test asks for it (20 s
    # for all 105 cases, local), and the ``fit_best`` ranking that
    # ``diagnose()`` makes of a case's data (about 150 s for the
    # truncated parametric case, which two of its tests make): the 3.12
    # parts made them again in each worker, about 270 s a run
    # (estimated).
    "surpyval/tests/test_json_serialisation.py",
    # The case's fit and what it predicts, read by up to five tests of a
    # case (all of them once: 108 s and 30 s, local; made again for each
    # test that reads them: 323 s and 59 s).
    "surpyval/tests/conformance/test_input_containers.py",
    "surpyval/tests/conformance/test_labels.py",
    # A case's fit to its own data, read by two tests of a case.
    "surpyval/tests/conformance/test_maximum.py",
    # The Bayesian studies: a scenario's intervals of functions are read
    # off the fits its parameters' test makes (cached in the process).
    "surpyval/tests/calibration/test_coverage_laplace_families.py",
    "surpyval/tests/calibration/test_coverage_laplace_regression.py",
    "surpyval/tests/calibration/test_coverage_mixture_cure_bayes.py",
    "surpyval/tests/calibration/test_sbc_bayes.py",
    "surpyval/tests/calibration/test_sbc_recurrent_bayes.py",
    # The band computed first on a fresh fit, of one case and level, which
    # five tests compare with (each worker made it again: for ExpoWeibull
    # at 1e-10 it is a third to a half of each test's time).
    "surpyval/tests/univariate/parametric/test_lr_band_call_order.py",
)

#: Parameters written before the one the tests of such a module share: the
#: side of the band asked for alone, of one case and level.
_NOT_SHARED = re.compile(r"^(lower|upper)-")

# Modules whose tests share a module-scoped fixture that takes long to
# build: the whole module is one unit, so one part and one worker build
# it once. Spread over several parts and workers, it was built again in
# each. Per entry: the fixture, one build (CI: the median setup time in
# the release runs' logs; local: ``--setup-only --durations=0`` on one
# core), the builds of the 3.12 parts of run 50343756084 (at most one a
# worker), and so the seconds saved a run. A module stays out when, kept
# together, it would take longer than the suite's longest unit already
# does (1375 s in that run): diagnostics/test_parametric_competing_risks.py
# and univariate/joint/test_joint_edge_bounds.py, whose tests are long
# themselves (DECISIONS.md, 18 Dec 2026).
SHARED_BY_MODULE = (
    # ``run``: 300 Bayesian fits, read by both its tests.
    "surpyval/tests/calibration/test_sbc_competing_risks_bayes.py",
    # ``bend_varying``: 113 s (CI), 7 builds: about 680 s.
    "surpyval/tests/univariate/joint/test_joint_spline.py",
    # ``_model()``, kept in the module: about 160 s (local) of 1,400 s, and
    # about 200 s (CI), 7 builds in the run of 6c96cdb8d: about 1,200 s.
    "surpyval/tests/univariate/joint/test_joint_marker_causes.py",
    # ``pair``: about 190 s (CI), 5 builds: about 760 s.
    "surpyval/tests/univariate/joint/test_joint_markers.py",
    # ``rate_in_level``: 63 s (CI), 5 builds: 250 s.
    "surpyval/tests/univariate/joint/test_joint_edges.py",
    # ``fits_well``: 60 s (CI), 3 builds: 120 s.
    "surpyval/tests/diagnostics/test_univariate.py",
    # ``reports``: 6 s (local), 15 builds: 80 s.
    "surpyval/tests/diagnostics/test_accelerated_life.py",
    # ``fitted``: 2.3 s (local), 32 builds: 70 s.
    "surpyval/tests/univariate/regression/test_formula_prediction.py",
    # ``model``: 57 s (CI), 2 builds: 57 s.
    "surpyval/tests/reference/test_joint_spline.py",
    # ``no_spread``: 28 s (local), 2 builds: 28 s.
    "surpyval/tests/univariate/test_pooled_rate.py",
    # Fits whose walks of the profiles and bounds several tests read (two
    # panel models, a CoxLewis; an ExpoWeibull, a NegativeBinomial, offset
    # fits): 550 s of processor time for the two (local, four workers),
    # where it was 720 s.
    "surpyval/tests/univariate/parametric/"
    "test_likelihood_ratio_after_search_check.py",
    "surpyval/tests/univariate/parametric/test_likelihood_ratio_edges.py",
)


def _shared_unit(nodeid):
    """The unit a test runs with: in a module of :data:`SHARED_BY_MODULE`,
    the module; in a module of :data:`SHARED_BY_PARAMETER`, every test
    with its parametrize id (so one ``--shard`` part and, under ``--dist
    loadgroup``, one worker computes what they share); otherwise the test
    itself. Read from the id alone, as xdist's controller sees no
    marks."""
    path, _, name = nodeid.partition("::")
    if path in SHARED_BY_MODULE:
        return path
    if path in SHARED_BY_PARAMETER and "[" in name and name.endswith("]"):
        shared = _NOT_SHARED.sub("", name[name.index("[") + 1 : -1])
        return f"{path}::[{shared}]"
    return nodeid


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_make_scheduler(config, log):
    """``--dist loadgroup``: xdist's groups, and each
    :func:`_shared_unit` in one worker.

    (xdist 3.8 marks a test's group by renaming it, which pytest 9.2
    ignores, so its ``xdist_group`` marks group nothing there; a unit
    here is read from the test id.)"""
    if config.getvalue("dist") != "loadgroup":
        return None
    if config.getoption("--shard") and _read_durations(
        config.getoption("--shard-durations")
    ):
        # The part's order is chosen (``_slowest_first``); xdist would
        # otherwise put the units of most tests first, not the longest.
        config.option.loadscopereorder = False
    from xdist.scheduler import LoadGroupScheduling

    class SharedUnits(LoadGroupScheduling):
        def _split_scope(self, nodeid):
            unit = _shared_unit(nodeid)
            if unit != nodeid:
                return unit
            return super()._split_scope(nodeid)

        def remove_node(self, node):
            # xdist 3.9's scope scheduling puts a crashed worker's
            # unfinished units back at the end of the queue with the test
            # that crashed it still unfinished, so that test runs again:
            # one that hangs until --hang-limit (or pytest-timeout) stops
            # its worker ran again at the end of the 0.33 release run's
            # part 6, and the run stalled there until its job was
            # cancelled. xdist reports the test as failed; mark it done so
            # only the tests queued behind it run again.
            workload = self.assigned_work.get(node, {})
            pending = (
                i
                for unit in workload.values()
                for i, d in unit.items()
                if not d
            )
            crashitem = next(pending, None)
            if crashitem is not None:
                workload[self._split_scope(crashitem)][crashitem] = True
            super().remove_node(node)
            return crashitem

    return SharedUnits(config, log)


def _listed(path):
    """The test ids listed in ``path``, one a line; ``#`` starts a
    comment."""
    try:
        with open(path) as f:
            lines = f.read().splitlines()
    except OSError as e:
        raise pytest.UsageError(f"--skip-listed {path}: {e}")
    return {
        line.split("#", 1)[0].strip()
        for line in lines
        if line.split("#", 1)[0].strip()
    }


CONFORMANCE = "surpyval/tests/conformance/"


def _sampled_out(items):
    """The conformance tests ``--conformance-sample`` leaves out: of each
    test function's parametrisations with a registered ``case``, all but
    the one whose parametrize id has the smallest CRC-32, for each case,
    and, where that one is marked slow, the first by the same order that
    is not. So the sample of the tests not marked slow (``-m 'not slow'``,
    which deselects before this) is part of the whole sample: what a push
    runs on 3.11 and 3.13 the release runs too. Tests with no ``case``
    parameter are all kept. Read from the ids, the parameters and the
    marks alone, so every process makes the same choice."""
    chosen = {}
    for item in items:
        callspec = getattr(item, "callspec", None)
        if not item.nodeid.startswith(CONFORMANCE) or callspec is None:
            continue
        case = callspec.params.get("case")
        name = getattr(case, "name", None)
        if not isinstance(name, str):
            continue
        test = item.nodeid.split("[", 1)[0]
        rank = (zlib.crc32(callspec.id.encode()), callspec.id)
        keys = [(test, name, "any")]
        if item.get_closest_marker("slow") is None:
            keys.append((test, name, "not slow"))
        for key in keys:
            if key not in chosen or rank < chosen[key][0]:
                chosen[key] = (rank, item.nodeid)
    keep = {nodeid for _, nodeid in chosen.values()}
    out = set()
    for item in items:
        callspec = getattr(item, "callspec", None)
        if (
            item.nodeid.startswith(CONFORMANCE)
            and callspec is not None
            and isinstance(
                getattr(callspec.params.get("case"), "name", None), str
            )
            and item.nodeid not in keep
        ):
            out.add(item.nodeid)
    return out


def _not_quicker(nodeids, durations, limit):
    """The tests of ``nodeids`` that ``--quicker-than`` leaves out: those of
    a ``_shared_unit`` whose recorded times add up to ``limit`` seconds or
    more. The time of a unit is that of all its recorded tests, also of
    those not among ``nodeids``: what they share takes as long for one of
    them. A test with no recorded time is new and always kept, in such a
    unit too: it is to be seen on the push that brings it."""
    seconds: dict = {}
    for i in sorted(durations):
        u = _shared_unit(i)
        seconds[u] = seconds.get(u, 0.0) + durations[i]
    return {
        i
        for i in nodeids
        if i in durations and seconds[_shared_unit(i)] >= limit
    }


def _subset(config, items):
    """``--skip-listed``, ``--conformance-sample`` and ``--quicker-than``:
    drop what they leave out, before the parts are chosen. Each chooses from
    all of ``items``, so what is left with all three is part of what is left
    with any of them."""
    drop = set()
    path = config.getoption("--skip-listed")
    if path:
        drop |= _listed(path)
    if config.getoption("--conformance-sample"):
        drop |= _sampled_out(items)
    limit = config.getoption("--quicker-than")
    if limit is not None:
        times = config.getoption("--shard-durations")
        durations = _read_durations(times)
        if durations is None:
            raise pytest.UsageError(
                f"--quicker-than {limit:g} needs the recorded times: name "
                "their file with --shard-durations"
                + (f" ({times} is not there)" if times else "")
            )
        drop |= _not_quicker([i.nodeid for i in items], durations, limit)
    if not drop:
        return
    keep = [item for item in items if item.nodeid not in drop]
    gone = [item for item in items if item.nodeid in drop]
    if gone:
        config.hook.pytest_deselected(items=gone)
    items[:] = keep


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """``--shard K/N``: keep the tests in part K of N.

    With ``--shard-durations`` naming a file of recorded times, the parts
    are balanced by those times (``_balanced_parts``); otherwise a test
    belongs to the part its id hashes to (CRC-32 of the test id, the same
    in every process). Either way the xdist workers and the controller
    agree on the part, and every test falls in exactly one part.
    Parametrised cases of one test land in different parts, which spreads
    the heavy families of cases; the tests of one ``_shared_unit`` land
    in one part, so what they share is computed once. With recorded
    times the part's slowest units run first (``_slowest_first``); the
    order depends only on the ids and the times, so every process has
    the same collection."""
    _subset(config, items)
    shard = config.getoption("--shard")
    if not shard:
        return
    try:
        k, n = (int(v) for v in shard.split("/"))
    except ValueError:
        raise pytest.UsageError(f"--shard takes K/N, not {shard!r}")
    if not 1 <= k <= n:
        raise pytest.UsageError(f"--shard {shard}: K must be in 1..N")
    durations = _read_durations(config.getoption("--shard-durations"))
    ids = [item.nodeid for item in items]
    units = {i: _shared_unit(i) for i in ids}
    if durations is None:
        parts = {i: zlib.crc32(u.encode()) % n for i, u in units.items()}
    else:
        parts = _balanced_parts(ids, durations, n, units)
    keep, drop = [], []
    for item in items:
        (keep if parts[item.nodeid] == k - 1 else drop).append(item)
    if drop:
        config.hook.pytest_deselected(items=drop)
    if durations is not None:
        by_id = {item.nodeid: item for item in keep}
        order = _slowest_first(list(by_id), durations, units)
        keep = [by_id[i] for i in order]
    items[:] = keep


# ``--store-durations``: each test's time, summed over its setup, call and
# teardown. Under xdist the reports reach the controller, which writes the
# file; the workers write nothing.
_durations: dict = {}


def pytest_runtest_logreport(report):
    _durations[report.nodeid] = (
        _durations.get(report.nodeid, 0.0) + report.duration
    )


def pytest_sessionfinish(session):
    path = session.config.getoption("--store-durations")
    if not path or hasattr(session.config, "workerinput"):
        return
    with open(path, "w") as f:
        json.dump(
            {k: round(v, 3) for k, v in sorted(_durations.items())},
            f,
            indent=0,
        )


def pytest_terminal_summary(terminalreporter, config):
    """With ``--store-durations``, the tests of a second or more in the log
    too: the file can be fetched only from where the run keeps it, the log
    is read anywhere. They are nearly all of a run's time."""
    if not config.getoption("--store-durations"):
        return
    slow = sorted(
        ((v, k) for k, v in _durations.items() if v >= 1.0),
        key=lambda pair: (-pair[0], pair[1]),
    )
    terminalreporter.section(f"{len(slow)} tests of a second or more")
    for seconds, test in slow:
        terminalreporter.write_line(f"time {seconds:.1f} {test}")


def pytest_runtest_setup(item):
    """Each test and doctest starts with no figure open: one that draws on
    ``plt.gca()`` would otherwise draw on the axes an earlier test left
    open in the same process (its labels and artists), and which test ran
    before it depends on how the run is split across workers. (A
    Crow-AMSAA plot test counted the scatter of a diagnostics panel left
    open before it.)"""
    if "matplotlib.pyplot" in sys.modules:
        sys.modules["matplotlib.pyplot"].close("all")


# ``surpyval/utils/score.py`` raises on import, to say where its function
# went (#653): the ``--doctest-modules`` run must not import it.
# ``surpyval/pymc/_rows.py`` and ``_still.py`` import pytensor at their top,
# which comes with PyMC and is not installed for that run; they have no
# examples.
collect_ignore = [
    "surpyval/utils/score.py",
    "surpyval/pymc/_rows.py",
    "surpyval/pymc/_still.py",
]
