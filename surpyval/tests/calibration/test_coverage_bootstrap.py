"""Coverage of the bootstrap bounds of plain models
(``method="bootstrap"`` on ``param_cb``, ``cb`` and ``quantile_cb``).

The limited-failure and zero-inflated studies
(``test_coverage_extra_parameters``) found their bootstrap intervals a
little narrow at 100 units. This study measures the same intervals on
the plain models, with no extra parameter, so that a shortfall can be
traced to the bootstrap itself or to the extra parameter.

Data: n = 30, 100 and 300 units from a Weibull (scale 10, shape 2) or a
LogNormal (``mu`` 2, ``sigma`` 0.5), right censored by an independent
uniform time on (0, 30) or (0, 25) (about 30% censored), as in
``test_coverage_parametric``. Each replicate is fitted by maximum
likelihood and bounded with ``n_boot = 200`` (the default until v0.36) and
``random_state = 1000 * seed + r``; the refits are drawn once and shared
by every bound of the replicate. At 90% and 95% the two-sided bounds on
every parameter, on ``sf`` at the true 10%, 50% and 90% quantiles, and
on those three quantiles (``quantile_cb``) are checked against the
truth. A plain model's bootstrap interval is the percentile interval of
the case bootstrap: the units drawn with replacement, each with its time
and censoring, and the model refitted (``surpyval/_bootstrap.py``,
``surpyval/univariate/parametric/_bootstrap.py``; since 10 December 2026,
#1630). Until then it was the bias-corrected percentile interval of the
parametric bootstrap (data simulated from the fitted model), and every
figure below up to that date is of that method.

200 replicates a design (seeds 331-336, fixed with the replicate counts
before the first run; see ``DECISIONS.md``), slack 0.01: the tolerance is
+/- 0.074 at 90% and +/- 0.056 at 95%. At 200 replicates a cell's Monte
Carlo standard error is about two points, so a shortfall of a point or
two shows in the pooled mean over the cells (printed at the end of the
run by ``surpyval/tests/conftest.py``) rather than in any one cell.

A replicate takes 5 to 12 seconds on one core (200 refits), so each
design runs its replicates in turn and the designs run side by side
(pytest-xdist); in CI each family is a group of its own. On the first run
(12 November 2026, an M-series Mac at two workers, shared with other
work) each design took 2,190 to 2,430 s.

What the first run found, and the fix: the intervals were about a point
short of nominal at every sample size, not only the smallest (85 of the
96 cells below nominal), because each bound was read from the refits
with the ``(n - 1) p`` rule, which puts every tail level nearer the
middle (at 200 refits a 95% interval spanned about 3.0-97.0% of the
refits' distribution). The bounds now use the ``(n + 1) p``-th refit
(then ``bca_bounds``). The same seeds gave the same refits, so only the
bounds moved. The mean coverage of each design's eight cells at 90% /
95%, before and after:

=========  =====  ==============  ==============
Family     Units  before          after
=========  =====  ==============  ==============
Weibull    30     0.876 / 0.923   0.884 / 0.937
Weibull    100    0.876 / 0.935   0.886 / 0.946
Weibull    300    0.876 / 0.940   0.888 / 0.949
LogNormal  30     0.859 / 0.913   0.877 / 0.924
LogNormal  100    0.883 / 0.934   0.896 / 0.949*
LogNormal  300    0.879 / 0.936   0.889 / 0.944
=========  =====  ==============  ==============

(After: the designs re-run replicate by replicate with the same seeds,
12 November 2026; * LogNormal at 100 units over its first 160
replicates only, every cell inside its tolerance.) At 200 replicates
a design's mean is uncertain by about a point. Weibull at 30 units
now passes every cell; LogNormal at 30 units still has one outside its
tolerance (``SHORTFALL``). The
likelihood-ratio bounds of the same families hold their level
(``test_coverage_parametric``).

The BCa study (``test_bca_coverage``, #1630): ``method="bca"``, the BCa
interval (Efron 1987) of the same refits, its acceleration from the
jackknife on the units (each row left out once). The same six designs,
data seeds, bootstrap seeds (``1000 * seed + r``), replicates (200),
levels (90% and 95%), bounds and rule as the percentile study above, so
the two intervals are compared on the same data, with ``n_boot = 1000``
(``BCA_N_BOOT``), the textbook guidance for BCa (Efron & Tibshirani 1993,
sections 14.3 and 19.3): its ends are read at adjusted, more extreme
levels, and its bias correction is estimated from the same refits, so
at 200 refits a shortfall could be the Monte Carlo error of its own
inputs. The first 200 refits at a seed are the percentile study's.
The design was fixed and committed before its first run (10 December
2026); its known shortfalls go in ``BCA_SHORTFALL``, with their
numbers, as they fall.

Its first run (11 December 2026, at cd34ab6): every cell of the six
designs inside the rule, ``BCA_SHORTFALL`` empty. Means over each
design's 8 cells, 90% / 95%: Weibull 0.879 / 0.929 (30 units), 0.888 /
0.940 (100), 0.883 / 0.940 (300); LogNormal 0.868 / 0.931 (30), 0.889 /
0.946 (100), 0.886 / 0.937 (300).
"""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import (
    Z_TOL,
    check_coverage,
    rate_se,
    smoke_reps,
    smoke_run,
)

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/univariate/parametric/distributions/lognormal.py",
    "surpyval/univariate/parametric/distributions/weibull.py",
)
#: The bounds this study covers (_covers.py).
COVERS = (
    *(
        covers(
            f"test_bootstrap_coverage[{name}-100]",
            name,
            ("param_cb", "cb:sf", "quantile_cb:qf"),
            "bootstrap",
        )
        for name in ("Weibull", "LogNormal")
    ),
    *(
        covers(
            f"test_bca_coverage[{name}-30]",
            name,
            ("param_cb", "cb:sf", "quantile_cb:qf"),
            "bca",
        )
        for name in ("Weibull", "LogNormal")
    ),
)

# A replicate takes about 6 CPU seconds locally with 200 refits and 35
# with the BCa study's 1000 (and its jackknife), each design in turn: the
# fewest replicates the smoke checks allow.
REPS = smoke_reps(200, smoke=4)
N_BOOT = 200
#: The BCa study's refits: B >= 1000 is the textbook guidance for BCa
#: (Efron & Tibshirani 1993, sections 14.3 and 19.3), its ends being read
#: at more extreme, adjusted levels and its bias correction estimated
#: from the same refits. Its first 200 refits at a seed are the
#: percentile study's 200 (one stream), so the two stay paired.
BCA_N_BOOT = 1000
LEVELS = (0.10, 0.05)
PROBS = np.array([0.1, 0.5, 0.9])

# (distribution, true parameters, censoring upper limit)
FAMILIES = {
    "Weibull": (sp.Weibull, [10.0, 2.0], 30.0),
    "LogNormal": (sp.LogNormal, [2.0, 0.5], 25.0),
}
# (family, n): seed
SEEDS = {
    ("Weibull", 30): 331,
    ("Weibull", 100): 332,
    ("Weibull", 300): 333,
    ("LogNormal", 30): 334,
    ("LogNormal", 100): 335,
    ("LogNormal", 300): 336,
}


def _sample(family, n, rng):
    dist, params, c_max = FAMILIES[family]
    true = dist.from_params(params)
    t = true.qf(rng.uniform(size=n))
    cens = rng.uniform(0, c_max, n)
    return np.minimum(t, cens), (cens < t).astype(int)


def _study(family, n, method="bootstrap", n_boot=N_BOOT):
    dist, params, _ = FAMILIES[family]
    seed = SEEDS[(family, n)]
    rng = np.random.default_rng(seed)
    true = dist.from_params(params)
    q_true = true.qf(PROBS)
    k = len(params)
    shape = (len(LEVELS), REPS)
    p_cb = np.empty(shape + (k, 2))
    s_cb = np.empty(shape + (len(PROBS), 2))
    q_cb = np.empty(shape + (len(PROBS), 2))
    censored = 0.0
    for r in range(REPS):
        x, c = _sample(family, n, rng)
        censored += c.mean() / REPS
        boot = {
            "method": method,
            "n_boot": n_boot,
            "random_state": 1000 * seed + r,
        }
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            model = dist.fit(x, c=c)
            for i, a in enumerate(LEVELS):
                p_cb[i, r] = [
                    model.param_cb(name, alpha_ci=a, **boot)
                    for name in dist.parameter_names
                ]
                s_cb[i, r] = model.cb(q_true, on="sf", alpha_ci=a, **boot)
                q_cb[i, r] = model.quantile_cb(PROBS, alpha_ci=a, **boot)
    print(f"{family} n={n}: {censored:.0%} censored")
    return p_cb, s_cb, q_cb


# The designs that put a cell outside its tolerance on the run after the
# bootstrap's percentiles were corrected (12 November 2026, the seeds
# above): known shortfalls, not to be met by a change of seed, replicate
# count or tolerance. Strict, so a fix shows as a pass. (Weibull at 30
# units was one on the first run, at 0.890 on the 95% quantile_cb of the
# 90% quantile; with the correction that cell covers 0.915 and every
# cell passes.)
class KnownShortfall(AssertionError):
    """A design whose failing cells are exactly its recorded ones, none
    worse than recorded by more than its tolerance."""


# Each entry: (reason, cells), a cell (target, level, recorded coverage),
# its target "<bound>[<index>]" as the study prints it. The expected
# failure is strict and raises only KnownShortfall: another cell failing,
# a listed one passing or getting worse than recorded by more than its
# tolerance, or any other error, fails the test (as in
# test_coverage_plain_families).
SHORTFALL = {
    # The case bootstrap's percentile interval (10 December 2026, #1630),
    # the same seeds: a property of the textbook method at 30 units,
    # recorded by the maintainer's decision of 10 December 2026, not
    # re-ruled. Cells from the run at 2fe25ee (the same intervals,
    # bit for bit, at cd34ab6).
    ("Weibull", 30): (
        "known shortfall of the percentile case bootstrap at 30 units: the "
        "cb(sf) and quantile_cb at the 90% quantile covered 0.825 at 90% "
        "(tolerance from 0.826) and 0.870 at 95% (from 0.894); the design's "
        "16 cells averaged 0.861 at 90% and 0.906 at 95%, all below nominal",
        (
            ("cb(sf)[2]", 0.90, 0.825),
            ("quantile_cb[2]", 0.90, 0.825),
            ("cb(sf)[2]", 0.95, 0.870),
            ("quantile_cb[2]", 0.95, 0.870),
        ),
    ),
    # Cells from the run at cd34ab6.
    ("LogNormal", 30): (
        "known shortfall of the percentile case bootstrap at 30 units: the "
        "cb(sf) and quantile_cb at the 10% quantile covered 0.770 at 90% "
        "(tolerance from 0.826) and 0.860 at 95% (from 0.894), and sigma's "
        "param_cb 0.890 at 95%; the design's 16 cells averaged 0.832 at 90% "
        "and 0.906 at 95%, all below nominal",
        (
            ("cb(sf)[0]", 0.90, 0.770),
            ("quantile_cb[0]", 0.90, 0.770),
            ("param_cb[1]", 0.95, 0.890),
            ("cb(sf)[0]", 0.95, 0.860),
            ("quantile_cb[0]", 0.95, 0.860),
        ),
    ),
}


def _cases(shortfall):
    return [
        pytest.param(
            family,
            n,
            marks=(
                [
                    pytest.mark.xfail(
                        strict=True,
                        raises=KnownShortfall,
                        reason=shortfall[(family, n)][0],
                    )
                ]
                if (family, n) in shortfall
                else []
            ),
        )
        for family, n in SEEDS
    ]


def _check(family, n, method, shortfall=None, n_boot=N_BOOT):
    dist, params, _ = FAMILIES[family]
    true = dist.from_params(params)
    q_true = true.qf(PROBS)
    p_cb, s_cb, q_cb = _study(family, n, method, n_boot)
    # Every cell is checked (and printed) before any failure is raised,
    # so a run's log holds the whole table.
    cells, failures = [], []
    for i, a in enumerate(LEVELS):
        label = f"{family} n={n} {method} {1 - a:.0%}"
        for bounds, truth, what in [
            (p_cb[i], np.asarray(params), "param_cb"),
            (s_cb[i], true.sf(q_true), "cb(sf)"),
            (q_cb[i], q_true, "quantile_cb"),
        ]:
            try:
                check_coverage(
                    bounds[..., 0],
                    bounds[..., 1],
                    truth,
                    1 - a,
                    label + " " + what,
                )
            except AssertionError as error:
                failures.append(str(error))
            # The same cells and rule as check_coverage, kept per cell
            lo, hi = bounds[..., 0], bounds[..., 1]
            cov = np.atleast_1d(((lo <= truth) & (truth <= hi)).mean(axis=0))
            tol = Z_TOL * rate_se(1 - a, REPS) + 0.01
            for k, c in enumerate(cov):
                cells.append(
                    {
                        "target": f"{what}[{k}]",
                        "level": round(1 - a, 2),
                        "coverage": float(c),
                        "tolerance": tol,
                        "ok": abs(c - (1 - a)) <= tol,
                    }
                )
    _judge(cells, failures, shortfall)


def _judge(cells, bad, shortfall):
    """Pass, fail, or raise ``KnownShortfall`` for a design's cells."""
    if smoke_run():
        assert not bad, "\n".join(bad)
        return
    if shortfall is None:
        assert not bad, "\n".join(bad)
        return
    reason, known = shortfall
    listed = {(target, level) for target, level, _ in known}
    failed = {(c["target"], c["level"]) for c in cells if not c["ok"]}
    assert failed == listed, (
        f"the cells outside their tolerance are {sorted(failed)}, and the "
        f"known shortfall is {sorted(listed)}: a cell that now passes "
        "leaves SHORTFALL, and a new one is investigated.\n" + "\n".join(bad)
    )
    # A listed cell may not fall by more than its tolerance below what
    # was recorded.
    now = {(c["target"], c["level"]): c for c in cells}
    worse = [
        "{} at {:.0%}: {:.4f}, recorded {:.4f} (tolerance {:.4f})".format(
            target,
            level,
            now[(target, level)]["coverage"],
            recorded,
            now[(target, level)]["tolerance"],
        )
        for target, level, recorded in known
        if now[(target, level)]["coverage"]
        < recorded - now[(target, level)]["tolerance"]
    ]
    assert not worse, (
        "a known shortfall has got worse by more than its tolerance:\n"
        + "\n".join(worse)
    )
    raise KnownShortfall(reason)


@pytest.mark.parametrize("family, n", _cases(SHORTFALL))
def test_bootstrap_coverage(family, n):
    _check(family, n, "bootstrap", SHORTFALL.get((family, n)))


#: The BCa study's known shortfalls: none before its first run.
BCA_SHORTFALL: dict = {}


@pytest.mark.parametrize("family, n", _cases(BCA_SHORTFALL))
def test_bca_coverage(family, n):
    # method="bca" (#1630): the BCa interval of the same refits, its
    # acceleration from the jackknife on the units. The same designs,
    # data seeds and bootstrap seeds as test_bootstrap_coverage, so the
    # two intervals are compared on the same data (and the BCa refits
    # begin with the percentile study's); the same replicates, levels
    # and rule; 1000 refits (BCA_N_BOOT). Fixed before its first run.
    _check(family, n, "bca", BCA_SHORTFALL.get((family, n)), BCA_N_BOOT)
