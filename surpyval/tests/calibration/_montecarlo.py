"""Monte Carlo acceptance rules shared by the calibration studies.

Each study simulates ``reps`` data sets from a model whose truth is known,
applies a method to each, and compares a Monte Carlo summary (a coverage, a
rejection rate, a standardised bias) with the value the method promises.

The tolerance rule
------------------
A summary passes when it is within

    ``Z_TOL`` Monte Carlo standard errors + ``slack``

of its target. The Monte Carlo standard error is that of the summary under
the *target* value (for a rate, ``sqrt(p (1 - p) / reps)`` at the nominal
``p``), so the band does not widen because a method is off. ``Z_TOL = 3``:
a correct method lands outside it with probability about 0.3% per check.

``slack`` is the allowance for the method being *approximate* at a finite
sample size -- the asymptotic interval that is 94.3% at n = 100 is not
wrong. It is set per study, stated beside the study, and kept at 0.01 for
coverages and sizes unless the study says otherwise; the sample sizes are
chosen large enough that a correct method is well inside that. The past
bugs this suite is designed around are far larger than 3 SE + slack: a
nominal 95% band that was really a 90% band, a test of nominal size 5%
rejecting a true null up to 89% of the time.

Every study uses a fixed seed, so a run is deterministic: a check that
passes today passes tomorrow unless the code changes. The 0.3% figure above
is how likely a correct method would have been to fail for the seed chosen,
not a flake rate.

Each check prints a one-line summary (run pytest with ``-rP`` to see them
for passing tests), so a run's log records how close every study is.

A coverage of a point or two short in every cell of a study is inside each
cell's tolerance at a few hundred replicates, so ``check_coverage`` also
keeps the coverages it checked (``POOLED``), and the run ends with the mean
of each study's cells at each level (``surpyval/tests/conftest.py``). That
mean is a report, not a check.

The smoke run
-------------
The release pull request runs each study as a *smoke run*: the same
study, seeds and code, at a handful of replicates, to show that it runs
and that nothing is grossly wrong -- an implementation bug, not a
statistical shortfall. The full studies run weekly on ``main``; the
maintainer's decisions of 15 and 18 December 2026 (DECISIONS.md). The switch is
the environment variable ``SURPYVAL_CALIBRATION_SMOKE=1`` (or pytest's
``--calibration-smoke``, which sets it); without it every study runs
exactly as written.

In a smoke run

- ``smoke_reps(full, smoke=SMOKE_REPS)`` returns ``min(full, smoke)``
  (``full`` unchanged otherwise). A study whose replicate takes minutes
  passes a smaller ``smoke=``. The seeds are the study's own, so a smoke
  run's replicates are the first of the full study's;
- ``check_rate`` and ``check_coverage`` fail a rate only if it is further
  than ``max(SMOKE_FLOOR, SMOKE_Z * rate_se(target, reps)) + slack`` from
  its target (0.15 or 5 Monte Carlo standard errors, whichever is wider,
  plus the study's own slack). At 20 replicates a nominal 0.95 coverage
  fails below 0.70 and a 0.90 one below 0.55; a 5% test's size above
  0.30. A correct method is that far off with a probability of about
  3e-5 a check at 20 replicates (about 5e-4 at four), one three points
  short (0.92) about twenty times that; the bugs the suite exists for
  (a 95% band that is a 50% one, a 5% test that rejects most of the
  time) fail;
- ``check_bias`` fails a standardised bias only beyond
  ``max(SMOKE_BIAS_FLOOR, t / sqrt(reps)) + slack``, where ``t`` is the
  Student-t quantile of ``reps - 1`` degrees of freedom at a two-sided
  ``SMOKE_TAIL`` (1e-4): a whole standard deviation of the estimates at
  least (1.3 at 20 replicates). The ratio of the standard errors to the
  spread fails only outside the band the spread's own chi-square
  sampling error gives at ``SMOKE_TAIL``, widened to at least
  ``SMOKE_SE_BAND`` (0.5 to 2), plus ``se_slack``: a standard error that
  is a variance, or off by ``sqrt(n)``, fails; one 30% out does not. At
  least ``SMOKE_MIN_FINITE`` (half) of the fits must give an estimate.
  The ratio is taken over the same replicates as the full rule's
  (``se_over_sd``), its band at their count;
- a mean curve (or any mean of ``reps`` replicates against its truth,
  with standard error ``se``) fails only beyond
  ``smoke_mean_tolerance(se, reps, slack)``: ``max(SMOKE_Z, t) * se +
  slack``, ``t`` the Student-t quantile of ``reps - 1`` degrees of
  freedom at a two-sided ``SMOKE_TAIL`` (4.9 standard errors at 20
  replicates, 14 at four);
- a variance estimated from ``reps`` replicates, as a ratio to the
  variance the method gives, fails only outside
  ``smoke_variance_band(reps)``: the ratio's own chi-square band at
  ``SMOKE_TAIL``, at least 0.25 to 4 (the squares of
  ``SMOKE_SE_BAND``); ``check_variance_ratio`` applies it;
- a study with its own assertions keeps them for the full run and puts a
  smoke check before them (``if smoke_run(): ...``), usually
  ``check_rate`` with the assertion's bound as the target.
- a strict xfail (a known shortfall) is made non-strict
  (``surpyval/tests/conftest.py``): at a few replicates the shortfall
  may not show.

Every tolerance in a smoke run is at least the full rule's at the same
replicate count, so a smoke run never fails where the full study would
pass at that count. Each line a check prints in a smoke run starts with
``SMOKE``, and the run ends with ``SMOKE_RULE`` (the test-suite
conftest): a smoke report is not a coverage result. The pooled mean is
not kept in a smoke run.
"""

import math
import multiprocessing
import os
from collections.abc import Callable, Mapping
from concurrent.futures import ProcessPoolExecutor
from multiprocessing.context import BaseContext

import numpy as np
import pytest

# The coverage count and a rate's Monte Carlo standard error are the
# package's own (``Parametric.coverage_check`` uses them): one engine.
from surpyval.utils._coverage import covered, rate_se

Z_TOL = 3.0
#: How much further from its target than recorded a known miss may be
#: (``check_bias``): the last digits of a fit differ between platforms.
RECORD_SLACK = 0.02

#: The environment variable that switches every study to its smoke run.
SMOKE_ENV = "SURPYVAL_CALIBRATION_SMOKE"
#: A smoke run's replicates, unless a study passes ``smoke=``.
SMOKE_REPS = 20
#: A smoke run's rate tolerance: ``max(SMOKE_FLOOR, SMOKE_Z * se)``.
SMOKE_Z = 5.0
SMOKE_FLOOR = 0.15
#: The two-sided tail of the smoke bands of ``check_bias``.
SMOKE_TAIL = 1e-4
SMOKE_BIAS_FLOOR = 1.0
SMOKE_SE_BAND = (0.5, 2.0)
SMOKE_MIN_FINITE = 0.5

#: The environment variable that caps the processes of every study's
#: pool (``process_pool``); unset, each study's own count stands.
WORKERS_ENV = "SURPYVAL_CALIBRATION_WORKERS"

#: What a smoke run checks, printed at the end of the run.
SMOKE_RULE = (
    "SMOKE RUN ({}=1): every study at a few replicates (at most {} unless "
    "it says fewer), failing only on a grossly wrong result. A rate or "
    "coverage fails only if further than max({}, {:g} Monte Carlo "
    "standard errors) plus the study's slack from its target; a "
    "standardised bias only beyond max({:g}, t / sqrt(reps)) plus slack, t "
    "the Student-t quantile at two-sided {:g}; se / sd only outside its "
    "chi-square band at {:g}, at least {:g} to {:g}; a mean curve only "
    "beyond max({:g}, t) standard errors plus slack; a variance ratio only "
    "outside its chi-square band, at least 0.25 to 4. These are not "
    "coverage results: the full studies run weekly on main."
).format(
    SMOKE_ENV,
    SMOKE_REPS,
    SMOKE_FLOOR,
    SMOKE_Z,
    SMOKE_BIAS_FLOOR,
    SMOKE_TAIL,
    SMOKE_TAIL,
    *SMOKE_SE_BAND,
    SMOKE_Z,
)

#: ``(nominal, coverages)`` of each ``check_coverage`` in the running test,
#: for the pooled summary at the end of the run; the test-suite conftest
#: moves them onto the test's report and empties the list.
POOLED: "list[tuple[float, list[float]]]" = []


def process_pool(max_workers: "int | None" = None) -> ProcessPoolExecutor:
    """A process pool for a study's replicates, whose workers start fresh
    (``forkserver``) where the platform's default would fork them.

    Forking copies a process that is multi-threaded by then (the BLAS
    threads, and pytest-xdist's own under ``-n``), which Python warns may
    deadlock the child. On GitHub's Linux runners it made
    ``test_coverage_distributional`` about twice as slow as with fresh
    workers (its bootstrap study 1467 s against 687 s on 30 October 2026),
    and the calibration "rest" group ran past its 60-minute limit. macOS
    and Windows start fresh workers already (``spawn``), and keep it.
    Each replicate is computed from its own job, so the results are the
    same either way.

    ``SURPYVAL_CALIBRATION_WORKERS`` caps the processes (for a local run
    on a shared machine, or to run as a four-core runner does: ``4``);
    unset, ``max_workers`` stands, as before. Which process computes a
    replicate changes no result.
    """
    cap = os.environ.get(WORKERS_ENV, "").strip()
    if cap:
        limit = int(cap)
        if limit < 1:
            raise ValueError(f"{WORKERS_ENV} must be at least 1, not {cap}")
        max_workers = min(max_workers or os.cpu_count() or 1, limit)
    context: BaseContext
    if multiprocessing.get_start_method() == "fork":
        context = multiprocessing.get_context("forkserver")
    else:
        context = multiprocessing.get_context()
    return ProcessPoolExecutor(max_workers=max_workers, mp_context=context)


def smoke_run() -> bool:
    """True in a smoke run (``SURPYVAL_CALIBRATION_SMOKE`` set to anything
    but empty, ``0``, ``false`` or ``no``)."""
    value = os.environ.get(SMOKE_ENV, "").strip().lower()
    return value not in ("", "0", "false", "no")


def smoke_reps(full: int, smoke: int = SMOKE_REPS) -> int:
    """A study's replicate count: ``full``, or in a smoke run
    ``min(full, smoke)``.

    ``smoke`` is the study's smoke count where ``SMOKE_REPS`` replicates
    would take more than a few minutes on a four-core runner.
    """
    if not smoke_run():
        return full
    if smoke < 1:
        raise ValueError(f"smoke must be at least 1, not {smoke}")
    return min(full, smoke)


def smoke_tolerance(target: float, reps: int, slack: float = 0.0) -> float:
    """The smoke run's tolerance for a rate estimated from ``reps``:
    ``max(SMOKE_FLOOR, SMOKE_Z * rate_se(target, reps)) + slack``."""
    return max(SMOKE_FLOOR, SMOKE_Z * rate_se(target, reps)) + slack


def smoke_mean_tolerance(
    se: "float | np.ndarray", reps: int, slack: "float | np.ndarray" = 0.0
) -> np.ndarray:
    """The smoke run's tolerance for a mean of ``reps`` replicates whose
    standard error is ``se``: ``max(SMOKE_Z, t) * se + slack``, ``t`` the
    Student-t quantile of ``reps - 1`` degrees of freedom at a two-sided
    ``SMOKE_TAIL``. At least ``SMOKE_Z`` standard errors; more at a few
    replicates, where ``se`` is itself an estimate."""
    from scipy import stats

    if reps < 2:
        raise ValueError(f"a mean's spread needs 2 replicates, not {reps}")
    t = float(stats.t.ppf(1.0 - SMOKE_TAIL / 2.0, reps - 1))
    return np.asarray(max(SMOKE_Z, t) * np.asarray(se, dtype=float) + slack)


def smoke_variance_band(reps: int) -> "tuple[float, float]":
    """The smoke run's band for the ratio of a variance estimated from
    ``reps`` replicates to the variance a method gives: the ratio's
    chi-square band (``reps - 1`` degrees of freedom) at a two-sided
    ``SMOKE_TAIL``, widened to at least 0.25 to 4 (``SMOKE_SE_BAND``
    squared)."""
    from scipy import stats

    if reps < 2:
        raise ValueError(f"a variance needs 2 replicates, not {reps}")
    k = reps - 1
    low = float(stats.chi2.ppf(SMOKE_TAIL / 2.0, k)) / k
    high = float(stats.chi2.ppf(1.0 - SMOKE_TAIL / 2.0, k)) / k
    return (
        min(SMOKE_SE_BAND[0] ** 2, low),
        max(SMOKE_SE_BAND[1] ** 2, high),
    )


def check_variance_ratio(ratio: float, reps: int, label: str) -> float:
    """The smoke rule for a variance ratio (simulated over the method's,
    the simulated one from ``reps`` replicates): fails only outside
    ``smoke_variance_band(reps)``. A smoke check: a study's full rule
    stays its own. Returns the ratio."""
    low, high = smoke_variance_band(reps)
    line = "SMOKE {}: {:.4f} (smoke band {:.4f} to {:.4f})".format(
        label, ratio, low, high
    )
    print(line)
    assert low <= ratio <= high, line
    return float(ratio)


def _report(label: str, value: float, target: float, tol: float) -> str:
    return "{}: {:.4f} (target {:.4f}, tolerance +/- {:.4f})".format(
        label, value, target, tol
    )


def _smoke_report(label: str, value: float, target: float, tol: float) -> str:
    return (
        "SMOKE {}: {:.4f} (target {:.4f}, smoke tolerance +/- {:.4f})".format(
            label, value, target, tol
        )
    )


def check_rate(
    hits: "int | float",
    reps: int,
    target: float,
    label: str,
    slack: float = 0.01,
    side: str = "both",
) -> float:
    """Assert that ``hits / reps`` is within the tolerance of ``target``.

    ``side="both"`` fails a rate too high or too low (a coverage or a test
    size), ``"lower"`` only a rate too low (a power that should be at least
    ``target``), ``"upper"`` only one too high. Returns the rate.
    """
    rate = float(hits) / reps
    if smoke_run():
        tol = smoke_tolerance(target, reps, slack)
        line = _smoke_report(label, rate, target, tol)
    else:
        tol = Z_TOL * rate_se(target, reps) + slack
        line = _report(label, rate, target, tol)
    print(line)
    if side in ("both", "lower"):
        assert rate >= target - tol, line
    if side in ("both", "upper"):
        assert rate <= target + tol, line
    return rate


def check_coverage(
    lower: np.ndarray,
    upper: np.ndarray,
    truth: "float | np.ndarray",
    nominal: float,
    label: str,
    slack: float = 0.01,
    pooled: bool = True,
) -> np.ndarray:
    """Coverage of ``truth`` by ``[lower, upper]`` over the first axis.

    ``lower`` and ``upper`` have one row per replicate (and optionally one
    column per quantity, each checked separately against ``nominal``). A
    ``nan`` bound counts as a miss: an interval the method failed to produce
    is not an interval that covered. Returns the coverages.

    ``pooled=False`` leaves the cells out of the pooled mean printed at the
    end of the run, for a target that is not the nominal level (a parameter
    on the edge of its space).
    """
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    reps = lower.shape[0]
    # the package's own count (``surpyval.utils._coverage``), which the
    # coverage check a user runs on a fitted model uses too
    hit = covered(lower, upper, truth)
    cov = np.atleast_1d(hit.mean(axis=0))
    if smoke_run():
        tol = smoke_tolerance(nominal, reps, slack)
        lines = [
            _smoke_report(f"{label} [{k}]", c, nominal, tol)
            for k, c in enumerate(cov)
        ]
        print("\n".join(lines))
        bad = [line for line, c in zip(lines, cov) if abs(c - nominal) > tol]
        assert not bad, "\n".join(bad)
        return cov
    tol = Z_TOL * rate_se(nominal, reps) + slack
    lines = [
        _report(f"{label} [{k}]", c, nominal, tol) for k, c in enumerate(cov)
    ]
    print("\n".join(lines))
    if pooled:
        POOLED.append((float(nominal), [float(v) for v in cov]))
    bad = [line for line, c in zip(lines, cov) if abs(c - nominal) > tol]
    assert not bad, "\n".join(bad)
    return cov


def check_bias(
    estimates: np.ndarray,
    truth: "float | np.ndarray",
    label: str,
    slack: float = 0.2,
    standard_errors: "np.ndarray | None" = None,
    se_slack: float = 0.1,
    recorded: "Mapping[str, tuple[float, str]] | None" = None,
) -> None:
    """Parameter recovery: bias relative to the estimator's spread.

    ``estimates`` has one row per replicate and one column per parameter.
    The standardised bias ``(mean - truth) / sd`` has Monte Carlo standard
    error ``1 / sqrt(reps)``; it must be within ``Z_TOL`` of those plus
    ``slack``. ``slack`` (default 0.2 of a standard deviation) allows for
    the O(1/n) small-sample bias every MLE has, which is O(1/sqrt(n)) of its
    spread (see ``test_recovery``).

    With ``standard_errors`` (the per-replicate standard errors the model
    reports, same shape) the reported error is checked against the actual
    spread as well: ``rms(se) / sd`` must be within ``Z_TOL / sqrt(2 reps)``
    (the Monte Carlo error of an estimated sd, to first order) plus
    ``se_slack`` of 1, where ``reps`` counts the replicates the ratio is
    taken over. The rms and the sd are taken over the same replicates
    (``se_over_sd``): those with a finite estimate and a finite standard
    error. A fit that gave an estimate but could not report its error is
    left out of that parameter's ratio, its sd and its rms alike, and
    counted on a line of its own after the ratio's; fewer than two such
    replicates fail the check (the maintainer's decision of 16 December
    2026, DECISIONS.md, #1668). The standardised bias is unchanged: it
    takes every replicate with a finite estimate.

    ``recorded`` holds the lines known to miss the rule, ``{line's label:
    (value, why)}``: a strict expected failure of that line alone, as
    ``_functions.check_lines`` has for coverages. The check fails if
    another line misses, if a recorded one passes (the record is out of
    date), or if it is further from its target than recorded, by more than
    ``RECORD_SLACK``. It ends the test it is called in, so call it last. A
    smoke run compares no record.
    """
    est = np.atleast_2d(np.asarray(estimates, dtype=float))
    if est.shape[0] == 1:
        est = est.T
    if smoke_run():
        _smoke_bias(est, truth, label, slack, standard_errors, se_slack)
        return
    reps = est.shape[0]
    ok = np.isfinite(est).all(axis=1)
    assert ok.mean() > 0.99, "{}: {} of {} fits failed".format(
        label, int((~ok).sum()), reps
    )
    est = est[ok]
    reps = est.shape[0]
    truth = np.broadcast_to(np.asarray(truth, dtype=float), est.shape[1:])
    sd = est.std(axis=0, ddof=1)
    z_bias = (est.mean(axis=0) - truth) / sd
    tol = Z_TOL / math.sqrt(reps) + slack
    recorded = {} if recorded is None else dict(recorded)
    bad: list[str] = []
    excused: list[str] = []

    def judge(name: str, value: float, target: float, tol: float, line: str):
        print(line)
        known = recorded.pop(name, None)
        if abs(value - target) <= tol:
            if known is not None:
                bad.append(f"{line}: recorded as a miss, now passes")
        elif known is None:
            bad.append(line)
        else:
            was, why = known
            further = (value - target) * np.sign(was - target)
            if not 0 < further <= abs(was - target) + RECORD_SLACK:
                bad.append(f"{line} (recorded: {was:.4f})")
            excused.append(f"{line}. {why}")

    for k in range(est.shape[1]):
        name = f"{label} standardised bias [{k}]"
        line = _report(name, z_bias[k], 0.0, tol)
        judge(name, z_bias[k], 0.0, tol, line)
    if standard_errors is not None:
        se = np.atleast_2d(np.asarray(standard_errors, dtype=float))
        if se.shape[0] == 1:
            se = se.T
        se = se[ok]
        for k in range(est.shape[1]):
            ratio, used = se_over_sd(est[:, k], se[:, k])
            if used < 2:
                line = _too_few_se(f"{label} se / sd [{k}]", used, reps)
                print(line)
                bad.append(line)
                continue
            tol_se = Z_TOL / math.sqrt(2.0 * used) + se_slack
            name = f"{label} se / sd [{k}]"
            line = _report(name, ratio, 1.0, tol_se)
            if used < reps:
                line += "\n" + _no_se(name, used, reps)
            judge(name, ratio, 1.0, tol_se, line)
    bad += [
        f"{name}: recorded, but there is no such line" for name in recorded
    ]
    assert not bad, "\n".join(bad)
    if excused:
        pytest.xfail("; ".join(excused))


def se_over_sd(
    estimates: np.ndarray, errors: np.ndarray
) -> "tuple[float, int]":
    """One parameter's ``rms(se) / sd`` over the same replicates: those
    whose estimate and standard error are both finite. Returns the ratio
    and the number of those replicates; the ratio is ``nan`` with fewer
    than two.

    Taking the two over different replicates (the sd over every finite
    estimate, the rms over the finite errors only) let one runaway fit
    whose error was ``nan`` inflate the sd alone and push the ratio
    towards 0 (#1599, #1668).
    """
    est = np.asarray(estimates, dtype=float)
    se = np.asarray(errors, dtype=float)
    has = np.isfinite(est) & np.isfinite(se)
    used = int(has.sum())
    if used < 2:
        return math.nan, used
    rms = math.sqrt(float(np.mean(se[has] ** 2)))
    return rms / float(est[has].std(ddof=1)), used


def _no_se(label: str, used: int, reps: int) -> str:
    return (
        "{}: {} of {} replicates with no standard error, left out of "
        "the rms and the sd".format(label, reps - used, reps)
    )


def _too_few_se(label: str, used: int, reps: int) -> str:
    return (
        "{}: {} of {} replicates with a standard error, too few for a "
        "ratio".format(label, used, reps)
    )


def _smoke_bias(
    est: np.ndarray,
    truth: "float | np.ndarray",
    label: str,
    slack: float,
    standard_errors: "np.ndarray | None",
    se_slack: float,
) -> None:
    """``check_bias``'s smoke rule (see the module's docstring)."""
    from scipy import stats

    ok = np.isfinite(est).all(axis=1)
    finite = int(ok.sum())
    assert (
        finite >= 2 and ok.mean() >= SMOKE_MIN_FINITE
    ), "SMOKE {}: {} of {} fits failed".format(
        label, est.shape[0] - finite, est.shape[0]
    )
    est = est[ok]
    k = finite - 1
    truth = np.broadcast_to(np.asarray(truth, dtype=float), est.shape[1:])
    sd = est.std(axis=0, ddof=1)
    z_bias = (est.mean(axis=0) - truth) / sd
    t = stats.t.ppf(1.0 - SMOKE_TAIL / 2.0, k)
    tol = max(SMOKE_BIAS_FLOOR, t / math.sqrt(finite)) + slack
    bad = []
    for j in range(est.shape[1]):
        line = _smoke_report(
            f"{label} standardised bias [{j}]", z_bias[j], 0.0, tol
        )
        print(line)
        if abs(z_bias[j]) > tol:
            bad.append(line)
    if standard_errors is not None:
        se = np.atleast_2d(np.asarray(standard_errors, dtype=float))
        if se.shape[0] == 1:
            se = se.T
        se = se[ok]
        for j in range(est.shape[1]):
            # the same replicates as the full rule (``se_over_sd``), and
            # the band at their count
            ratio, used = se_over_sd(est[:, j], se[:, j])
            name = f"SMOKE {label} se / sd [{j}]"
            if used < 2:
                line = _too_few_se(name, used, finite)
                print(line)
                bad.append(line)
                continue
            dof = used - 1
            low = math.sqrt(dof / stats.chi2.ppf(1.0 - SMOKE_TAIL / 2.0, dof))
            high = math.sqrt(dof / stats.chi2.ppf(SMOKE_TAIL / 2.0, dof))
            # never narrower than the full rule's band at this count
            full = Z_TOL / math.sqrt(2.0 * used)
            low = min(SMOKE_SE_BAND[0], low, 1.0 - full) - se_slack
            high = max(SMOKE_SE_BAND[1], high, 1.0 + full) + se_slack
            line = "{}: {:.4f} (smoke band {:.4f} to {:.4f})".format(
                name, ratio, low, high
            )
            if used < finite:
                line += "\n" + _no_se(name, used, finite)
            print(line)
            if ratio < low or ratio > high:
                bad.append(line)
    assert not bad, "\n".join(bad)


def simulate_nhpp(
    rng: np.random.Generator,
    cif: Callable,
    inv_cif: Callable,
    systems: int,
    t_end: float,
) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
    """Time-terminated NHPP data in ``xicn`` form.

    Each system's event count over ``[0, t_end]`` is Poisson with mean
    ``cif(t_end)`` and, given the count, its times are ``inv_cif`` of sorted
    uniforms on ``[0, cif(t_end)]``; one censoring row closes each system at
    ``t_end``. Written from the definition, not with the package's
    simulators, so a fault in those cannot cancel one in a fit.
    """
    xs: list = []
    ids: list = []
    cs: list = []
    total = cif(t_end)
    for k in range(systems):
        m = rng.poisson(total)
        times = np.sort(inv_cif(total * rng.uniform(size=m)))
        xs.extend([*times, t_end])
        ids.extend([k] * (m + 1))
        cs.extend([0] * m + [1])
    return np.array(xs), np.array(ids), np.array(cs)


def simulate_intervention(
    rng: np.random.Generator,
    scale: "float | np.ndarray",
    shape: float,
    ratio: float,
    interventions: "list | np.ndarray",
    ends: "list | np.ndarray",
) -> "tuple[np.ndarray, np.ndarray]":
    """Failure times of power-law systems whose intensity is multiplied by
    ``ratio`` after an intervention, in ``(x, i)`` form.

    System ``q`` (``i = q``) is observed on ``(0, ends[q]]`` with the
    cumulative intensity :math:`(t / \\text{scale}_q)^\\text{shape}`
    before ``interventions[q]`` and ``ratio`` times its increments after
    it (``shape = 1``: an HPP of rate ``1 / scale``). Given each period's
    Poisson count, its times are the inverse cumulative intensity of
    uniforms. Written from the definition, not with the package's
    simulators.
    """
    xs: list = []
    ids: list = []
    scales = np.broadcast_to(np.asarray(scale, dtype=float), len(ends))
    for q, (tau, end) in enumerate(zip(interventions, ends)):
        cut = min(tau, end)
        lo, hi = (cut / scales[q]) ** shape, (end / scales[q]) ** shape
        before = lo * rng.uniform(size=rng.poisson(lo))
        after = lo + (hi - lo) * rng.uniform(
            size=rng.poisson(ratio * (hi - lo))
        )
        times = scales[q] * np.concatenate([before, after]) ** (1 / shape)
        xs.extend(np.sort(times))
        ids.extend([q] * times.size)
    return np.array(xs), np.array(ids)
