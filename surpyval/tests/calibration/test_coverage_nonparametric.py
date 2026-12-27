"""Coverage of the non-parametric pointwise bounds and simultaneous bands.

Four studies:

- **Pointwise** ``cb`` of Kaplan-Meier, Nelson-Aalen and Fleming-Harrington
  (default log(-log) bounds) at the true quartiles of a censored Weibull
  sample, n = 100; and the Kaplan-Meier's other interval types ('log',
  'logit', 'arcsine', 'peto', 'rothman') on the same design.
- **Competing risks**: the pointwise ``cb`` of ``CompetingRisks``' cumulative
  incidence (Aalen's variance, log(-log) bounds) at two times of a
  simulated wear-out-or-shock sample, n = 200, at 95% and 90%.
- **Simultaneous** ``band`` (Hall-Wellner and equal precision, with their
  defaults: the arcsine-square-root scale, and for the equal precision
  band the times with 0.1 <= a <= 0.9): the whole true survival curve,
  over the range the band covers, must lie inside it. Over the first to
  the last event and on the log(-log) scale, the defaults until v0.22, the
  equal precision band covered about 0.89, at n = 100 and at n = 400,
  most of its misses at the first few event times (#390).
- **One-sided bands** (#1640): the lower Hall-Wellner and equal precision
  bands with their defaults, 500 samples each on the same design as the
  two-sided bands (seeds 211 and 212): the whole true survival curve, over
  the band's range, must lie above it. (A band on ``ff`` or ``Hf`` is the
  band on ``sf`` mapped by a monotone function, so it covers exactly when
  the band on ``sf`` does: no study of its own.)
- **The bootstrap band** (#1640 part 3; Akritas 1986): the Hall-Wellner
  band with its critical value from 1000 resamples (the default), on the
  same Weibull design at n = 30 and n = 100, 500 samples each (seeds 213
  and 214, each sample's resampling seeded from the study's generator):
  two-sided and lower, at 90% and 95%, the whole true curve over the band's
  range checked as above, slack 0.015. Its known shortfalls go in
  ``BOOTSTRAP_BAND_SHORTFALL``, keyed per (cell, level) with the coverage
  recorded, strict and raising only ``KnownShortfall``, as in
  ``test_coverage_bootstrap``: empty before the first run.
- **Band critical values**, checked against an independent Monte Carlo of
  the limiting Brownian bridge, two-sided and (#1640, seed 210)
  one-sided. This is the check that sees a critical value 1.5% low
  (coverage 94.4% for 95%), which no finite-sample coverage study of
  practical size can: it needs a Monte Carlo error of about 0.1%.
  The Monte Carlo here is exact up to the grid's linear boundary, not a
  grid approximation of the supremum: between grid points the bridge is a
  Brownian bridge between the two values it takes there, whose probability
  of touching a straight boundary is known in closed form, so each path
  contributes its probability of staying inside rather than an indicator
  of doing so at the grid points. (The old simulated critical value did the
  latter, and so missed the excursions between grid points.)

- **Empirical likelihood** (#1638): ``cb(method='lr')`` of Kaplan-Meier,
  Nelson-Aalen and Fleming-Harrington on the pointwise design above (its
  own seed), two-sided and lower at 95%; and Turnbull's for current-status
  data (Banerjee and Wellner 2001, against their tabled quantile of
  ``D``), on Banerjee and Wellner's (2005) first simulation: event and
  inspection times both Exponential(1), ``t0 = log 2`` (``F(t0) = 0.5``),
  n = 100, two-sided at 95%, 1000 replicates. Fixed before the first
  run; reported as they come.

Slack: 0.01 for the pointwise bounds and 0.015 for the bands, whose
approximation is asymptotic in the whole curve rather than at one time;
0.0005 for the critical values, whose only approximation is the linear
boundary within a grid step.
"""

import warnings

import numpy as np
import pytest
from scipy.stats import kstwobign

import surpyval as sp
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import (
    Z_TOL,
    check_coverage,
    check_rate,
    rate_se,
    smoke_reps,
    smoke_run,
)
from surpyval.univariate.nonparametric.nonparametric import NonParametric

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/diagnostics/",
    "surpyval/univariate/competing_risks/",
    "surpyval/univariate/nonparametric/_bands.py",
    "surpyval/univariate/nonparametric/_empirical_likelihood.py",
    "surpyval/univariate/nonparametric/_turnbull_npmle.py",
    "surpyval/univariate/nonparametric/fleming_harrington.py",
    "surpyval/univariate/nonparametric/kaplan_meier.py",
    "surpyval/univariate/nonparametric/nelson_aalen.py",
    "surpyval/univariate/nonparametric/nonparametric.py",
    "surpyval/univariate/nonparametric/nonparametric_fitter.py",
    "surpyval/univariate/nonparametric/turnbull.py",
    "surpyval/univariate/parametric/distributions/weibull.py",
)
#: The bounds this study covers (_covers.py).
COVERS = (
    *(
        covers(f"test_pointwise_coverage[{name}]", name, "cb:sf", "wald")
        for name in ("KaplanMeier", "NelsonAalen", "FlemingHarrington")
    ),
    *(
        covers(
            f"test_pointwise_coverage_empirical_likelihood[{name}]",
            name,
            "cb:sf",
            "lr",
        )
        for name in ("KaplanMeier", "NelsonAalen", "FlemingHarrington")
    ),
    covers(
        "test_current_status_coverage_empirical_likelihood",
        "Turnbull",
        "cb:sf",
        "lr",
    ),
    covers(
        "test_pointwise_coverage_by_type",
        "KaplanMeier",
        "cb:sf",
        "wald",
        "every other bound_type",
    ),
    covers(
        "test_band_coverage[hall-wellner]",
        "KaplanMeier",
        "band:sf",
        "hall-wellner",
    ),
    covers("test_band_coverage[nair]", "KaplanMeier", "band:sf", "nair"),
    covers(
        "test_bootstrap_band_coverage[100]",
        "KaplanMeier",
        "band:sf",
        "bootstrap",
    ),
    covers(
        "test_competing_risks_cif_coverage",
        "CompetingRisks[Nelson-Aalen]",
        "cb:cif",
        "wald",
    ),
    covers(
        "test_competing_risks_rmtl_coverage",
        "CompetingRisks[Nelson-Aalen]",
        "rmtl",
        "wald",
    ),
    covers(
        "test_parametric_competing_risks_rmtl_coverage",
        "ParametricCompetingRisks",
        "rmtl",
        "wald",
    ),
)

TRUE = sp.Weibull.from_params([10.0, 1.5])
N = 100
C_MAX = 25.0  # uniform censoring on (0, C_MAX): about 30% censored


def _sample(rng):
    t = TRUE.qf(rng.uniform(size=N))
    cens = rng.uniform(0, C_MAX, N)
    return np.minimum(t, cens), (cens < t).astype(int)


@pytest.mark.parametrize(
    "name", ["KaplanMeier", "NelsonAalen", "FlemingHarrington"]
)
def test_pointwise_coverage(name):
    fitter = getattr(sp, name)
    rng = np.random.default_rng(201)
    t_eval = TRUE.qf(np.array([0.25, 0.5, 0.75]))
    truth = TRUE.sf(t_eval)
    reps = smoke_reps(2000)
    lo, hi = np.empty((reps, 3)), np.empty((reps, 3))
    lo1 = np.empty((reps, 3))
    for r in range(reps):
        x, c = _sample(rng)
        model = fitter.fit(x, c=c)
        b = model.cb(t_eval, on="sf")
        lo[r], hi[r] = b[:, 0], b[:, 1]
        lo1[r] = model.cb(t_eval, on="sf", bound="lower")
    check_coverage(lo, hi, truth, 0.95, name + " cb(sf)")
    check_coverage(lo1, np.inf, truth, 0.95, name + " cb(sf, 'lower')")


@pytest.mark.parametrize(
    "name", ["KaplanMeier", "NelsonAalen", "FlemingHarrington"]
)
def test_pointwise_coverage_empirical_likelihood(name):
    # The empirical-likelihood interval (method='lr', #1638) on the design
    # of test_pointwise_coverage, with a seed of its own.
    fitter = getattr(sp, name)
    rng = np.random.default_rng(210)
    t_eval = TRUE.qf(np.array([0.25, 0.5, 0.75]))
    truth = TRUE.sf(t_eval)
    reps = smoke_reps(2000)
    lo, hi = np.empty((reps, 3)), np.empty((reps, 3))
    lo1 = np.empty((reps, 3))
    for r in range(reps):
        x, c = _sample(rng)
        model = fitter.fit(x, c=c)
        b = model.cb(t_eval, on="sf", method="lr")
        lo[r], hi[r] = b[:, 0], b[:, 1]
        lo1[r] = model.cb(t_eval, on="sf", bound="lower", method="lr")
    check_coverage(lo, hi, truth, 0.95, name + " cb(sf, method='lr')")
    check_coverage(
        lo1, np.inf, truth, 0.95, name + " cb(sf, 'lower', method='lr')"
    )


def test_current_status_coverage_empirical_likelihood():
    # Banerjee and Wellner's (2005) simulation 1: F and G Exponential(1),
    # t0 = log 2, n = 100 (their likelihood ratio interval covered 0.940
    # in 1000 replicates). The bound of F(t0) is that of sf(t0) mapped.
    rng = np.random.default_rng(211)
    t0, n, reps = np.log(2.0), 100, smoke_reps(1000)
    lo, hi = np.empty(reps), np.empty(reps)
    for r in range(reps):
        inspect = rng.exponential(1.0, n)
        failed = rng.exponential(1.0, n) <= inspect
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sp.Turnbull.fit(inspect, c=np.where(failed, -1, 1))
        b = model.cb([t0], on="sf", method="lr")[0]
        lo[r], hi[r] = b
    check_coverage(
        lo, hi, 0.5, 0.95, "Turnbull current status cb(method='lr')"
    )


@pytest.mark.parametrize(
    "bound_type", ["log", "logit", "arcsine", "peto", "rothman"]
)
def test_pointwise_coverage_by_type(bound_type):
    # The other interval types of the Kaplan-Meier's ``cb``, on the same
    # design as the default's above (n = 100, the true quartiles), two-sided
    # and lower at 95%. The same seed for every type: the same samples.
    rng = np.random.default_rng(206)
    t_eval = TRUE.qf(np.array([0.25, 0.5, 0.75]))
    truth = TRUE.sf(t_eval)
    reps = smoke_reps(2000)
    lo, hi = np.empty((reps, 3)), np.empty((reps, 3))
    lo1 = np.empty((reps, 3))
    for r in range(reps):
        x, c = _sample(rng)
        model = sp.KaplanMeier.fit(x, c=c)
        b = model.cb(t_eval, on="sf", bound_type=bound_type)
        lo[r], hi[r] = b[:, 0], b[:, 1]
        lo1[r] = model.cb(
            t_eval, on="sf", bound="lower", bound_type=bound_type
        )
    label = f"KaplanMeier cb(sf, bound_type={bound_type!r})"
    if bound_type == "peto":
        # Peto's variance, S^2 (1 - S) / Y, counts the units at risk at t
        # only, fewer than the information behind the estimate once
        # censoring has thinned the risk set, so it overstates the
        # variance late in follow-up and the interval is conservative there
        # (Dorey and Korn, 1987). This check is one-sided (at least nominal
        # less the tolerance). It was made so after the first run, whose
        # two-sided check failed on over-coverage only: the lower bound at
        # the third quartile covered 0.9770 (two-sided interval 0.9565).
        for name, lower, upper in (
            ("", lo, hi),
            (", 'lower'", lo1, np.full_like(lo1, np.inf)),
        ):
            hits = (lower <= truth) & (truth <= upper)
            for k in range(truth.size):
                check_rate(
                    int(hits[:, k].sum()),
                    reps,
                    0.95,
                    f"{label}{name} [{k}]",
                    side="lower",
                )
        return
    check_coverage(lo, hi, truth, 0.95, label)
    check_coverage(lo1, np.inf, truth, 0.95, label + ", 'lower'")


def _band_covers(model, method, bound="two-sided", **kw):
    """Whether the true sf lies inside the band wherever it is defined.

    The band is a step function, constant on ``[x_j, x_{j+1})``. The true
    sf is continuous and decreasing, so over that step it is largest at
    ``x_j`` and smallest just before ``x_{j+1}``: the band holds on the
    whole step when the first is below the upper edge and the second above
    the lower edge.
    """
    xs = model.x
    if bound == "lower":
        lower = model.band(method=method, bound="lower", **kw)
        band = np.c_[lower, np.where(np.isnan(lower), np.nan, np.inf)]
    else:
        band = model.band(method=method, **kw)
    valid = np.flatnonzero(np.isfinite(band[:, 0]))
    ends = np.append(xs[1:], xs[-1])
    lo, hi = band[valid, 0], band[valid, 1]
    return bool(
        np.all(TRUE.sf(xs[valid]) <= hi) and np.all(TRUE.sf(ends[valid]) >= lo)
    )


@pytest.mark.parametrize("method", ["hall-wellner", "nair"])
def test_band_coverage(method):
    rng = np.random.default_rng(202 if method == "nair" else 203)
    reps = smoke_reps(500)
    hits = np.empty(reps, dtype=bool)
    for r in range(reps):
        x, c = _sample(rng)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            hits[r] = _band_covers(sp.KaplanMeier.fit(x, c=c), method)
    check_rate(
        hits.sum(),
        reps,
        0.95,
        f"KaplanMeier band({method}) coverage",
        slack=0.015,
    )


@pytest.mark.parametrize("method", ["hall-wellner", "nair"])
def test_one_sided_band_coverage(method):
    # #1640: the design fixed before its first run; 500 samples, seeds 211
    # (Hall-Wellner) and 212 (equal precision), slack 0.015 as above.
    # The equal precision case is run by hand (BY_HAND in
    # .github/calibration_plan.py): 0.9160 on 10 Dec 2026 (4 h 51 min),
    # passed; Hall-Wellner 0.9620 in its group.
    rng = np.random.default_rng(212 if method == "nair" else 211)
    # The equal precision band takes about half a minute a replicate
    # locally: four in a smoke run.
    reps = smoke_reps(500, smoke=4 if method == "nair" else 20)
    hits = np.empty(reps, dtype=bool)
    for r in range(reps):
        x, c = _sample(rng)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sp.KaplanMeier.fit(x, c=c)
            hits[r] = _band_covers(model, method, bound="lower")
    check_rate(
        hits.sum(),
        reps,
        0.95,
        f"KaplanMeier band({method}, bound='lower') coverage",
        slack=0.015,
    )


class KnownShortfall(AssertionError):
    """A design whose failing cells are exactly its recorded ones, none
    worse than recorded by more than its tolerance."""


#: The bootstrap band's known shortfalls, by sample size: (reason, cells),
#: a cell (side, level, recorded coverage). Empty before the first run
#: (the design above, fixed 11 Dec 2026); a cell outside its tolerance on
#: a run is recorded here as it fell, not met by a change of seed,
#: sample size or tolerance.
BOOTSTRAP_BAND_SHORTFALL: dict = {
    # The first run (11 Dec 2026, the code at 53e85e9; the same cells, bit
    # for bit, on a rerun): a property of the textbook method at 30 units,
    # not re-ruled. Every cell of both designs was below nominal (n = 30:
    # 0.836 / 0.912 two-sided, 0.786 / 0.872 lower, at 90% / 95%; n = 100,
    # passing: 0.864 / 0.932, 0.848 / 0.908). Investigated on the first 200
    # samples at n = 30: the bootstrap critical value was a median 13%
    # below the Brownian bridge's on the same samples (whose lower band
    # covered 0.88 at 90% against the bootstrap's 0.77); the misses fall
    # mid-range (a median of 14 at risk), not in the tail; 19 of 46 come
    # only from the true curve's fall within a step, which the bootstrap
    # world, whose truth is the step function, does not have.
    30: (
        "known shortfall of the bootstrap band at 30 units: two-sided 0.836 "
        "at 90% (tolerance from 0.845), lower 0.786 at 90% (from 0.845) and "
        "0.872 at 95% (from 0.906); its bootstrap critical value runs about "
        "13% below the Brownian bridge's there",
        (
            ("two-sided", 0.90, 0.836),
            ("lower", 0.90, 0.786),
            ("lower", 0.95, 0.872),
        ),
    ),
}

_BOOT_LEVELS = (0.10, 0.05)
_BOOT_SIDES = ("two-sided", "lower")


def _bootstrap_band_cases():
    return [
        pytest.param(
            n,
            marks=(
                [
                    pytest.mark.xfail(
                        strict=True,
                        raises=KnownShortfall,
                        reason=BOOTSTRAP_BAND_SHORTFALL[n][0],
                    )
                ]
                if n in BOOTSTRAP_BAND_SHORTFALL
                else []
            ),
        )
        for n in (30, 100)
    ]


@pytest.mark.parametrize("n", _bootstrap_band_cases())
def test_bootstrap_band_coverage(n):
    # #1640 part 3: the design fixed before its first run (see the module
    # docstring); 500 samples, seed 213 (n = 30) and 214 (n = 100).
    rng = np.random.default_rng(213 if n == 30 else 214)
    reps = smoke_reps(500)
    hits = {
        (s, a): np.empty(reps, dtype=bool)
        for s in _BOOT_SIDES
        for a in _BOOT_LEVELS
    }
    for r in range(reps):
        t = TRUE.qf(rng.uniform(size=n))
        cens = rng.uniform(0, C_MAX, n)
        x, c = np.minimum(t, cens), (cens < t).astype(int)
        seed = int(rng.integers(2**32))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sp.KaplanMeier.fit(x, c=c)
            for side, alpha in hits:
                hits[side, alpha][r] = _band_covers(
                    model,
                    "bootstrap",
                    bound=side,
                    alpha_ci=alpha,
                    random_state=seed,
                )
    # Every cell is checked (and printed) before any failure is raised.
    cells, failures = [], []
    for (side, alpha), h in hits.items():
        level = round(1 - alpha, 2)
        tol = Z_TOL * rate_se(level, reps) + 0.015
        try:
            check_rate(
                h.sum(),
                reps,
                level,
                f"KaplanMeier band(bootstrap, n={n}, bound='{side}') "
                f"coverage at {level:.0%}",
                slack=0.015,
            )
        except AssertionError as error:
            failures.append(str(error))
        cells.append(
            {
                "target": side,
                "level": level,
                "coverage": float(h.mean()),
                "tolerance": tol,
                "ok": abs(h.mean() - level) <= tol,
            }
        )
    if smoke_run():
        # the recorded shortfall is the full run's
        assert not failures, "\n".join(failures)
        return
    _judge(cells, failures, BOOTSTRAP_BAND_SHORTFALL.get(n))


def _judge(cells, bad, shortfall):
    """Pass, fail, or raise ``KnownShortfall`` for a design's cells (as
    ``test_coverage_bootstrap._judge``)."""
    if shortfall is None:
        assert not bad, "\n".join(bad)
        return
    reason, known = shortfall
    listed = {(target, level) for target, level, _ in known}
    failed = {(c["target"], c["level"]) for c in cells if not c["ok"]}
    assert failed == listed, (
        f"the cells outside their tolerance are {sorted(failed)}, and the "
        f"known shortfall is {sorted(listed)}: a cell that now passes "
        "leaves the shortfall, and a new one is investigated.\n"
        + "\n".join(bad)
    )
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


def _inside_probability(
    c, a_l, a_u, standardized, n_paths, rng, two_sided=True
):
    """P(|B(a)| <= b(a) for all a in [a_l, a_u]) for a Brownian bridge B,
    with b = c (Hall-Wellner) or c sqrt(a (1 - a)) (equal precision).

    Each path is simulated exactly at the grid points; its contribution is
    the probability that the bridge between consecutive points stays inside
    the (linearly interpolated) boundary, ``(1 - e^{-2(b0 - x)(b1 - y)/h})``
    for the upper edge times the same for the lower edge (the upper edge
    alone, and no ``|.|``, for ``two_sided=False``).
    """
    if standardized:
        # Uniform in log-odds: the boundary bends most near a_l.
        lg = np.linspace(
            np.log(a_l / (1 - a_l)), np.log(a_u / (1 - a_u)), 4001
        )
        grid = 1.0 / (1.0 + np.exp(-lg))
        bound = c * np.sqrt(grid * (1.0 - grid))
    else:
        grid = np.linspace(a_l, a_u, 2001)
        bound = np.full(grid.size, c)
    out = 0.0
    chunk = 50_000
    for start in range(0, n_paths, chunk):
        m = min(chunk, n_paths - start)
        x = rng.normal(0.0, np.sqrt(grid[0] * (1.0 - grid[0])), m)
        w = ((np.abs(x) if two_sided else x) <= bound[0]).astype(float)
        for k in range(1, grid.size):
            a0, a1 = grid[k - 1], grid[k]
            h = a1 - a0
            mean = x * (1.0 - a1) / (1.0 - a0)
            sd = np.sqrt(h * (1.0 - a1) / (1.0 - a0))
            y = mean + sd * rng.standard_normal(m)
            b0, b1 = bound[k - 1], bound[k]
            inside = (np.abs(y) if two_sided else y) <= b1
            with np.errstate(over="ignore", invalid="ignore"):
                up = -np.expm1(-2.0 * (b0 - x) * (b1 - y) / h)
                dn = (
                    -np.expm1(-2.0 * (b0 + x) * (b1 + y) / h)
                    if two_sided
                    else 1.0
                )
            w *= np.where(inside, up * dn, 0.0)
            x = y
        out += w.sum()
    return out / n_paths


@pytest.mark.parametrize(
    "a_l, a_u, standardized",
    [
        (0.0, 1.0 - 1e-9, False),
        (0.05, 0.6, False),
        (0.05, 0.6, True),
        (0.2, 0.9, True),
    ],
)
def test_band_critical_value(a_l, a_u, standardized):
    rng = np.random.default_rng(204)
    crit = NonParametric._band_critical_value(a_l, a_u, 0.05, standardized)
    if a_l == 0.0 and not standardized:
        # Over the whole range the supremum of |B| is Kolmogorov's.
        assert crit == pytest.approx(kstwobign.ppf(0.95), abs=1e-6)
    n_paths = 200_000
    p = _inside_probability(crit, a_l, a_u, standardized, n_paths, rng)
    tol = Z_TOL * rate_se(0.95, n_paths) + 0.0005
    line = "critical value {:.5f} on [{}, {}] ({}): P(inside) {:.5f}".format(
        crit, a_l, a_u, "nair" if standardized else "hall-wellner", p
    )
    print(line + f" (target 0.95, tolerance +/- {tol:.5f})")
    assert abs(p - 0.95) <= tol, line
    # The design sees the old error: a value 1.5% low is outside tolerance.
    p_low = _inside_probability(
        0.985 * crit, a_l, a_u, standardized, n_paths, rng
    )
    print(f"  at 0.985 x critical value: P(inside) {p_low:.5f}")
    assert p_low < 0.95 - tol


@pytest.mark.parametrize(
    "a_l, a_u, standardized",
    [(0.05, 0.6, False), (0.05, 0.6, True), (0.2, 0.9, True)],
)
def test_one_sided_band_critical_value(a_l, a_u, standardized):
    # #1640: the one-sided critical values by the same Monte Carlo, the
    # design of the two-sided check above (200,000 paths, its tolerance,
    # and the check that a value 1.5% low is seen), seed 210.
    rng = np.random.default_rng(210)
    crit = NonParametric._band_critical_value(
        a_l, a_u, 0.05, standardized, two_sided=False
    )
    n_paths = 200_000
    p = _inside_probability(
        crit, a_l, a_u, standardized, n_paths, rng, two_sided=False
    )
    tol = Z_TOL * rate_se(0.95, n_paths) + 0.0005
    line = (
        "one-sided critical value {:.5f} on [{}, {}] ({}): P(inside) "
        "{:.5f}".format(
            crit, a_l, a_u, "nair" if standardized else "hall-wellner", p
        )
    )
    print(line + f" (target 0.95, tolerance +/- {tol:.5f})")
    assert abs(p - 0.95) <= tol, line
    p_low = _inside_probability(
        0.985 * crit, a_l, a_u, standardized, n_paths, rng, two_sided=False
    )
    print(f"  at 0.985 x critical value: P(inside) {p_low:.5f}")
    assert p_low < 0.95 - tol


def _true_wear_cif(t):
    """The cumulative incidence of wear (a Weibull(100, 3) latent life)
    with shocks (an exponential latent life, mean 150) competing."""
    from scipy.integrate import quad

    wear = sp.Weibull.from_params([100.0, 3.0])
    return quad(lambda u: wear.df(u) * np.exp(-u / 150.0), 0.0, t)[0]


@pytest.mark.parametrize("alpha_ci", [0.05, 0.1])
def test_competing_risks_cif_coverage(alpha_ci):
    # n = 200 with uniform censoring on (0, 250); at t = 50 and 100 the
    # true CIF is 0.09 and 0.40. (At a time with no event of the cause
    # yet, the bound is [0, 0] and misses, as a Kaplan-Meier's [1, 1]
    # does; past the last time it is NaN.)
    from surpyval.univariate.competing_risks import CompetingRisks

    rng = np.random.default_rng(205)
    t_eval = np.array([50.0, 100.0])
    truth = np.array([_true_wear_cif(t) for t in t_eval])
    reps, n = smoke_reps(2000), 200
    lo, hi = np.empty((reps, 2)), np.empty((reps, 2))
    for r in range(reps):
        t_wear = 100.0 * rng.weibull(3.0, n)
        t_shock = rng.exponential(150.0, n)
        t_cens = rng.uniform(0.0, 250.0, n)
        x = np.minimum.reduce([t_wear, t_shock, t_cens])
        e = np.where(
            x == t_cens, None, np.where(t_wear < t_shock, "wear", "shock")
        ).astype(object)
        b = CompetingRisks.fit(x, e).cb(t_eval, "wear", alpha_ci=alpha_ci)
        lo[r], hi[r] = b[:, 0], b[:, 1]
    label = f"CompetingRisks cb(cif) at {1 - alpha_ci:.0%}"
    check_coverage(lo, hi, truth, 1 - alpha_ci, label)


def _true_wear_rmtl(tau):
    """The time lost to wear up to ``tau`` in the design above: the area
    under its cumulative incidence, ``int_0^tau (tau - u) f(u) e^{-u /
    150} du``."""
    from scipy.integrate import quad

    wear = sp.Weibull.from_params([100.0, 3.0])
    return quad(
        lambda u: (tau - u) * wear.df(u) * np.exp(-u / 150.0),
        0.0,
        tau,
        epsabs=0.0,
        epsrel=1e-12,
    )[0]


def _wear_or_shock(rng, n):
    t_wear = 100.0 * rng.weibull(3.0, n)
    t_shock = rng.exponential(150.0, n)
    t_cens = rng.uniform(0.0, 250.0, n)
    x = np.minimum.reduce([t_wear, t_shock, t_cens])
    e = np.where(
        x == t_cens, None, np.where(t_wear < t_shock, "wear", "shock")
    ).astype(object)
    return x, e


def test_competing_risks_rmtl_coverage():
    # The 95% interval of the restricted mean time lost to wear, at
    # tau = 75 and 110 (true 5.29 and 17.65), n = 200, on the design of
    # the cumulative incidence's study above. (The first run used 125,
    # which some replicates' largest time falls short of, about 0.2% of
    # them: rmtl refuses a tau past the data, and the run stopped there.)
    from surpyval.univariate.competing_risks import CompetingRisks

    rng = np.random.default_rng(207)
    taus = np.array([75.0, 110.0])
    truth = np.array([_true_wear_rmtl(t) for t in taus])
    reps, n = smoke_reps(2000), 200
    lo, hi = np.empty((reps, 2)), np.empty((reps, 2))
    for r in range(reps):
        model = CompetingRisks.fit(*_wear_or_shock(rng, n))
        for k, tau in enumerate(taus):
            res = model.rmtl("wear", tau=tau)
            lo[r, k], hi[r, k] = res["lower"], res["upper"]
    check_coverage(lo, hi, truth, 0.95, "CompetingRisks rmtl")


def test_rmtl_diff_size():
    # Two groups of 150 from the same design: the z-test of no difference
    # in the time lost to wear by tau = 100 should reject 5% of the time.
    from surpyval.univariate.competing_risks import CompetingRisks

    rng = np.random.default_rng(208)
    reps, n = smoke_reps(2000), 150
    rejected = 0
    for _ in range(reps):
        a = CompetingRisks.fit(*_wear_or_shock(rng, n))
        b = CompetingRisks.fit(*_wear_or_shock(rng, n))
        rejected += sp.rmtl_diff(a, b, "wear", tau=100.0)["p_value"] < 0.05
    check_rate(rejected, reps, 0.05, "rmtl_diff size at 5%")


def test_parametric_competing_risks_rmtl_coverage():
    # The parametric fit's delta-method interval (on the logit of rmtl /
    # tau) with a Weibull for each cause, correctly specified (the shock's
    # exponential is a Weibull of shape 1), n = 200, tau = 100 (true
    # 13.37).
    from surpyval.univariate.competing_risks import ParametricCompetingRisks

    rng = np.random.default_rng(209)
    tau = 100.0
    truth = _true_wear_rmtl(tau)
    reps, n = smoke_reps(500), 200
    lo, hi = np.empty(reps), np.empty(reps)
    for r in range(reps):
        x, e = _wear_or_shock(rng, n)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ParametricCompetingRisks.fit(x, e, dist=sp.Weibull)
        res = model.rmtl("wear", tau=tau)
        lo[r], hi[r] = res["lower"], res["upper"]
    check_coverage(
        lo[:, None], hi[:, None], truth, 0.95, "ParametricCompetingRisks rmtl"
    )
