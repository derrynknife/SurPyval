"""Coverage of every confidence bound of the plain parametric
distributions, by every method: Wald, likelihood ratio and bootstrap.

``test_coverage_parametric``, ``test_coverage_new_families``,
``test_coverage_generalized_gamma`` and ``test_coverage_bootstrap`` check
six families, mostly on their parameters and ``sf``. This study runs one
design over every plain ``surpyval.Parametric`` family of the
conformance registry, on every bound each offers.

The design (fixed, with the seeds, on 5 December 2026, before the first
full run; see ``DECISIONS.md``)
----------------------------------------------------------------------
*Truth.* Each family at the parameters in ``FAMILIES``: n = 100 units
for a family of one or two parameters, 200 for one of three or four and
for the BetaGeometric (whose two parameters are one more than a
Geometric's).

*Data.* Lifetimes are the true quantile function of uniforms, and

- ``complete``: every lifetime observed;
- ``right``: each unit censored at the true quantile of an independent
  uniform on (0, 5/3), never if that is past 1: 30% censored in every
  family, the censoring times spread over the lifetimes' own range
  (whole numbers for a discrete family);
- ``interval``: inspected at the true 1/8, ..., 7/8 quantiles, so every
  lifetime is left censored (before the first inspection), interval
  censored or right censored (after the last);
- ``truncated``: each unit enters at the true quantile of a uniform on
  (0, 1/2) and is seen only if it has not failed by then (left
  truncation), and is then right censored as in ``right`` on what is
  left of its life (30% censored).

Every family has ``complete`` and ``right``, but the Uniform (whose MLE
refuses censored data) and the Beta and Beta4 (proportions and bounded
measurements, and slow), which have ``complete`` alone; ``interval``
and ``truncated`` are run for the Weibull, LogNormal, Gamma and
Exponential.

*Bounds.* At each replicate the model is fitted by maximum likelihood,
and these two-sided bounds are checked against the truth:

- ``param_cb`` on every parameter;
- ``cb`` on ``sf``, ``ff``, ``Hf``, ``hf`` and ``df`` at the true 10%,
  50% and 90% quantiles;
- ``quantile_cb`` at 10% and 50%, and ``mean_cb``;
- ``rmst_cb`` to the true 90% quantile (the truth is the integral of
  the true survival function from 0, by quadrature);
- ``mrl_cb`` at the true median;
- ``cs_cb`` on ``sf``, at the true median, over the window to the true
  75% quantile (its ``ff`` and ``Hf`` are the same interval mapped).

What a family does not offer is not called (``_targets``): a discrete
family has no ``rmst_cb`` and no bootstrap; ``mean_cb`` and ``cs_cb``
have no bootstrap; the Uniform has no Wald bounds. The Wald bounds use
each bound's default transform, so the families between them cover
every one: the log-log band behind ``sf``, ``ff`` and ``Hf``, the log
(for a discrete family the logit) of ``hf`` and ``df``, a parameter's
log, logit or own scale, and the mean's log above the support's start
or own scale on the whole line.

*Levels and replicates.* 95% for every bound (the bootstrap's at 90% as
well, from the same refits, ``n_boot = 200``, the default until v0.36). The
tolerance is three Monte Carlo standard errors and the slack of 0.01
(``_montecarlo``).

- Wald: 1000 replicates, as the earlier Wald studies. The tolerance is
  +/- 0.0307; a cell's standard error is 0.69 points, so a coverage 2.5
  points off is 3.6 standard errors from the level, and a cell fails
  half the time when it is 3.1 points off.
- Wald for the GeneralizedGamma, Beta4 and BetaGeometric (``slow``: 1
  to 2.5 seconds a replicate, for the fit and the numerical summaries),
  likelihood ratio and bootstrap (seconds a replicate): 300 replicates.
  The tolerance is +/- 0.0477; a cell's standard error is 1.26 points,
  so a coverage 2.5 points off is two standard errors from the level,
  and a cell fails half the time when it is 4.8 points off.

A shortfall smaller than a cell's tolerance shows in the mean over a
study's cells, printed at the end of the run, and in the two sides'
misses printed with each cell.

A discrete family's ``quantile_cb`` inverts the band on ``ff``
(Brookmeyer and Crowley), and a quantile that is a whole number is
covered more often than the level: it must cover at least the level
less the tolerance (``_at_least``), and is left out of the pooled mean.

*Seeds.* Each (family, data, method) study's replicates are the
children of ``numpy.random.SeedSequence([SEED, family, data, method])``
(the positions in ``FAMILIES``, ``DATA`` and ``METHODS``), and a
bootstrap bound's ``random_state`` is its replicate's own seed.

*Counting.* A bound that is ``nan``, or that raised, is a miss; so is
every bound of a replicate whose fit raised. Each study prints how many
of each there were, and one line per cell with the coverage and the
share of misses on each side (truth below the lower bound, truth above
the upper), so a one-sided fault shows.

*What is left out, for its cost.* The whole study was planned to add
about two runner-hours to the release run. One replicate's time on one
core was measured on 5 December 2026 with three replicates of other
seeds (900001 to 900003: the timings alone were read, and no coverage)
before the settings were fixed:

- the GeneralizedF altogether (4 to 8 seconds a Wald replicate, and
  over 40 seconds for one likelihood-ratio bound on a function); its
  bounds on the parameters, ``sf``, the B10 life and the mean are in
  ``test_coverage_new_families``;
- the likelihood-ratio ``mrl_cb`` and ``rmst_cb`` wherever the function
  is an integral worked out numerically inside the search (seconds to a
  minute a bound): they are checked where it is closed form or a short
  sum (``FAST_SUMMARIES`` and the discrete families' ``mrl_cb``);
- the likelihood-ratio bounds of the ExpoWeibull, GeneralizedGamma and
  Beta4 (21, 30 and 90 seconds a replicate), the NegativeBinomial (10)
  and the BetaGeometric; those of the Gompertz and InverseGaussian on
  ``right`` data (3 and 5; their parameters' are in
  ``test_coverage_new_families``) and of the DiscreteWeibull on
  ``complete`` data (6); and on ``interval`` and ``truncated`` data all
  but the Weibull's;
- the bootstrap, except for the studies in ``BOOTSTRAP`` (a replicate
  is 200 refits and their summaries: 0.3 seconds for the Exponential, 4
  to 17 for the others measured). ``test_coverage_bootstrap`` has the
  Weibull's and LogNormal's on right-censored data.

Each study runs its replicates on every core (``process_pool``).

Results (the first full run, 5 December 2026, these seeds)
----------------------------------------------------------
91 studies (the two probability models among them) and 2,096 cells; no
fit raised and no bound was ``nan``. On three local cores the Wald
studies took 48 minutes, the likelihood-ratio studies 95 and the
bootstrap studies 62.

- Wald (50 studies, 1,136 cells): 1,120 inside tolerance, covering
  0.903 to 0.987 (mean 0.949). The 16 outside, in 12 studies: ``df`` at
  the median of the one-parameter families (Exponential 0.908 to 0.911
  on censored and truncated data, Rayleigh 0.906 and 0.918, Geometric
  0.890 and 0.904; #1587), and the Poisson's (1.000: a design gap,
  below); the Gamma's 10% quantile and
  density there on truncated data (0.905 and 0.916; #1586); the
  BetaGeometric's mean on right-censored data (0.893; #1588); and the
  Beta4's four parameters (0.680 to 0.827; #1589: not only the edge
  ``alpha`` = 2 is on, as ``b``, with the regular ``beta`` = 3, covers
  0.740).
- Likelihood ratio (33 studies, 706 cells): 683 inside tolerance,
  covering 0.910 to 0.977 (mean 0.947). Outside: all 21 cells of the
  Uniform (0.533 to 0.837: the critical value is a chi-square(1)'s for
  an end of the support; #1584), and the Poisson's ``df`` at the median
  (0.113 and 0.160: a design gap, below).

*A design gap: the Poisson's* ``df`` *at the median.* The Poisson's
truth is ``mu`` = 5 and its median is 5, so that cell's truth is the
mass at its own mean: the truth is at the mass's maximum over ``mu``.
The estimate of it is then never above the truth, a correct upper
bound is that maximum itself, and whether the truth is "inside" is
decided by rounding (the likelihood-ratio bound was within an ulp or
the search's tolerance of it, 7e-12 below on a sample checked). The
four cells (Wald 1.000 twice; likelihood ratio 0.113 and 0.160) say
nothing about either bound's coverage. They stay, as the truth and the
comparison were fixed before the run, recorded in ``SHORTFALL`` as a
design gap and not under #1587; a truth off the whole numbers would
make the cell informative, which is the maintainer's to choose.
- Bootstrap (6 studies, 246 cells at 90% and 95%; these figures are of
  the parametric bootstrap's bias-corrected interval, which the case
  bootstrap's percentile interval replaced on 10 December 2026, #1630):
  the five studies of
  the Weibull, Exponential, Rayleigh and Normal are inside tolerance in
  every cell (0.850 to 0.917 at 90%, mean 0.898; 0.923 to 0.967 at 95%,
  mean 0.946). The Uniform's intervals on its ends never held the truth
  (0.000; 32 of its 42 cells outside; #1585).
- Bootstrap, the case bootstrap's percentile interval (#1630; the same
  design, seeds and rule, rerun at 2fe25ee): the Exponential (complete,
  right), Rayleigh and Normal are inside tolerance in every cell
  (pooled 0.884 to 0.907 at 90%, 0.924 to 0.943 at 95%). The Weibull
  runs under nominal in all 42 cells (pooled 0.868 / 0.927), and one is
  outside: ``param_cb`` of ``beta`` at 90%, 0.8367 against a tolerance
  from 0.838 (misses 0.107 below, 0.057 above). The Uniform: see
  ``SHORTFALL``.

The BCa study (``test_bca_coverage``, #1630; fixed before its first
run): ``method="bca"`` on the designs whose percentile interval is
outside the rule, apart from the Uniform's (``BCA_STUDIES``: the
Weibull, complete). The same samples, seeds (the percentile study's),
targets, truths, levels, 300 replicates and rule; 1000 refits
(``BCA_N_BOOT``), the textbook guidance for BCa (Efron & Tibshirani
1993, sections 14.3 and 19.3). Every cell is checked; a known shortfall
goes in ``BCA_SHORTFALL``, with its numbers. Its first run (11 December
2026, at cd34ab6): every cell inside the rule, 0.883 / 0.944 over 21
cells at 90% / 95%, ``beta`` 0.870 / 0.913.

Each is a strict expected failure in ``SHORTFALL``, with its numbers.
Those of #1584 to #1589 are labelled a property of the method: each is
the textbook method's own behaviour, documented where the bound is
(#1642) and not corrected (``DECISIONS.md``, 10 Dec 2026).

The probability models
----------------------
A Bernoulli or Binomial fit has one bound, ``param_cb("p")``, in closed
form from the counts, by four methods (``"exact"``, the default,
``"wald"``, ``"lr"`` and ``"jeffreys"``). Its coverage needs no
simulation: it is the sum of the binomial probabilities of the counts
whose interval holds ``p`` (``test_probability_models``), for a
Bernoulli of 100 trials and a Binomial of 20 observations of 10 trials,
at ``p`` = 0.3 and 95%. The exact (Clopper-Pearson) interval must cover
at least 95%; the others within 0.02 of it: there is no Monte Carlo
error, but the coverage of an interval from a count moves up and down
with ``p`` by a point or so at 100 to 200 trials (Brown, Cai and
DasGupta, 2001), so the slack is 0.02, not 0.01. The Bernoulli's four
intervals cover 0.963, 0.963, 0.950 and 0.950, and the Binomial's 0.955,
0.947, 0.947 and 0.947.
"""

import json
import os
import warnings
from dataclasses import dataclass

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import binom

import surpyval as sp
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import (
    POOLED,
    Z_TOL,
    process_pool,
    rate_se,
    smoke_reps,
    smoke_run,
    smoke_tolerance,
)

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/_likelihood_ratio/",
    "surpyval/univariate/parametric/discrete_fitter.py",
    "surpyval/univariate/parametric/distributions/",
)

SEED = 20261205
SLACK = 0.01
N_BOOT = 200
#: The refits of a BCa bound (``test_bca_coverage``).
BCA_N_BOOT = 1000
#: The designs of the BCa study (``test_bca_coverage``).
BCA_STUDIES = (("Weibull", "complete"),)
PROBS = (0.1, 0.5, 0.9)
QUANTILES = (0.1, 0.5)
ON = ("sf", "ff", "Hf", "hf", "df")
METHODS = ("wald", "lr", "bootstrap")
DATA = ("complete", "right", "interval", "truncated")
# A bootstrap or BCa replicate (200 or 1000 refits and their summaries)
# takes up to most of a minute locally: eight of them in a smoke run.
REPS = {
    "wald": smoke_reps(1000),
    "lr": smoke_reps(300),
    "bootstrap": smoke_reps(300, smoke=8),
    "bca": smoke_reps(300, smoke=8),
}
#: The Wald replicates of a ``slow`` family.
SLOW_REPS = smoke_reps(300)
LEVELS = {
    "wald": (0.05,),
    "lr": (0.05,),
    "bootstrap": (0.10, 0.05),
    "bca": (0.10, 0.05),
}


@dataclass(frozen=True)
class Family:
    params: tuple
    n: int = 100
    discrete: bool = False
    #: Seconds a Wald replicate: ``SLOW_REPS`` of them.
    slow: bool = False
    #: The data it is studied on.
    data: tuple = ("complete", "right")
    #: The data its likelihood-ratio bounds are studied on.
    lr: tuple = ("complete", "right")
    #: The data its bootstrap bounds are studied on.
    bootstrap: tuple = ()


_ALL = ("complete", "right", "interval", "truncated")
# The order is part of the seeds: add a family at the end.
FAMILIES = {
    "Weibull": Family(
        (10.0, 2.0), data=_ALL, lr=_ALL, bootstrap=("complete",)
    ),
    "Exponential": Family((0.1,), data=_ALL, bootstrap=("complete", "right")),
    "Gamma": Family((3.0, 0.3), data=_ALL),
    "LogNormal": Family((2.0, 0.5), data=_ALL),
    "LogLogistic": Family((10.0, 3.0)),
    "ExpoWeibull": Family((10.0, 2.0, 1.5), n=200, lr=()),
    "GeneralizedGamma": Family((2.0, 0.5, 0.7), n=200, slow=True, lr=()),
    "Gompertz": Family((0.1, 0.01), lr=("complete",)),
    "InverseGaussian": Family((10.0, 20.0), lr=("complete",)),
    "BirnbaumSaunders": Family((0.5, 10.0)),
    "Rayleigh": Family((8.0,), bootstrap=("complete",)),
    "Normal": Family((10.0, 2.0), bootstrap=("right",)),
    "Gumbel": Family((10.0, 2.0)),
    "GumbelLEV": Family((10.0, 2.0)),
    "Logistic": Family((10.0, 2.0)),
    # Its MLE refuses censored data (the estimates are the sample's
    # extremes), and it has no covariance, so no Wald bounds (#460).
    "Uniform": Family(
        (2.0, 15.0),
        data=("complete",),
        lr=("complete",),
        bootstrap=("complete",),
    ),
    "Beta": Family((2.0, 3.0), data=("complete",), lr=("complete",)),
    "Beta4": Family(
        (2.0, 3.0, 1.0, 11.0), n=200, slow=True, data=("complete",), lr=()
    ),
    "Poisson": Family((5.0,), discrete=True),
    "Geometric": Family((0.2,), discrete=True),
    "NegativeBinomial": Family((3.0, 0.4), discrete=True, lr=()),
    "DiscreteWeibull": Family((0.9, 1.5), discrete=True, lr=("right",)),
    "BetaGeometric": Family(
        (2.0, 3.0), n=200, discrete=True, slow=True, lr=()
    ),
}
#: Whose mean residual life and restricted mean are closed form, so
#: that their likelihood-ratio bounds take a moment.
FAST_SUMMARIES = ("Weibull", "Exponential", "Rayleigh")
#: The families without Wald bounds.
NO_WALD = ("Uniform",)


def _reps(name, method):
    if method == "wald" and FAMILIES[name].slow:
        return SLOW_REPS
    return REPS[method]


def _studies():
    out = []
    for name, family in FAMILIES.items():
        for data in family.data:
            for method in METHODS:
                if method == "wald" and name in NO_WALD:
                    continue
                if method == "lr" and data not in family.lr:
                    continue
                if method == "bootstrap" and data not in family.bootstrap:
                    continue
                out.append((name, data, method))
    return out


def _targets(name, method):
    """The bounds of family ``name`` checked by ``method``, by label."""
    family = FAMILIES[name]
    dist = getattr(sp, name)
    # (the BCa study checks the percentile bootstrap's bounds)
    method = "bootstrap" if method == "bca" else method
    out = [f"param:{p}" for p in dist.parameter_names]
    out += [f"{on}@{p}" for on in ON for p in PROBS]
    out += [f"quantile@{p}" for p in QUANTILES]
    if method != "bootstrap":
        out += ["mean", "cs"]
    summaries = method != "lr" or name in FAST_SUMMARIES
    if not family.discrete and summaries:
        out.append("rmst")
    if (summaries or family.discrete) and not (
        family.discrete and method == "bootstrap"
    ):
        out.append("mrl")
    return out


def _truth(name):
    """The true value of every target of ``name``, by label."""
    family = FAMILIES[name]
    dist = getattr(sp, name)
    true = dist.from_params(list(family.params))
    q = np.asarray(true.qf(np.array([0.1, 0.5, 0.75, 0.9])), dtype=float)
    x = q[[0, 1, 3]]
    out = dict(
        zip((f"param:{p}" for p in dist.parameter_names), family.params)
    )
    for on in ON:
        values = np.asarray(getattr(true, on)(x), dtype=float)
        out.update({f"{on}@{p}": v for p, v in zip(PROBS, values)})
    out["quantile@0.1"], out["quantile@0.5"] = q[0], q[1]
    out["mean"] = float(true.mean())
    out["mrl"] = float(np.asarray(true.mrl(q[1])))
    out["cs"] = float(np.asarray(true.cs(q[2] - q[1], q[1])))
    if not family.discrete:
        # The area under the true survival function from 0 to tau (as
        # documented, from 0 on the whole line too), by quadrature, not
        # the package's restricted mean.
        out["rmst"] = quad(lambda u: float(true.sf(u)), 0.0, q[3], limit=200)[
            0
        ]
    return out, q


def _sample(name, data, rng):
    """One data set, as the keyword arguments of ``fit``."""
    family = FAMILIES[name]
    true = getattr(sp, name).from_params(list(family.params))
    n = family.n

    def quantile(u):
        return np.asarray(true.qf(np.clip(u, 0.0, 1.0)), dtype=float)

    if data == "complete":
        return {"x": quantile(rng.uniform(size=n))}
    if data == "interval":
        t = quantile(rng.uniform(size=n))
        edges = quantile(np.arange(1, 8) / 8.0)
        k = np.searchsorted(edges, t, side="left")
        low = edges[np.clip(k - 1, 0, 6)]
        high = edges[np.clip(k, 0, 6)]
        c = np.where(k == 0, -1, np.where(k == 7, 1, 2))
        low = np.where(c == -1, high, low)
        high = np.where(c == 1, low, high)
        return {"x": np.column_stack([low, high]), "c": c}
    entry = np.zeros(n)
    if data == "truncated":
        entry = rng.uniform(0.0, 0.5, size=n)
    u = entry + (1.0 - entry) * rng.uniform(size=n)
    w = entry + (1.0 - entry) * rng.uniform(0.0, 5.0 / 3.0, size=n)
    t = quantile(u)
    cens = np.where(w < 1.0, quantile(w), np.inf)
    out = {"x": np.minimum(t, cens), "c": (cens < t).astype(int)}
    if data == "truncated":
        out["tl"] = quantile(entry)
    return out


def _call(found, errors, label, bound, levels):
    """Record ``bound(alpha)`` at every level under ``label``; a bound
    that raises is ``nan`` (a miss), and counted."""
    for i, alpha in enumerate(levels):
        try:
            value = np.asarray(bound(alpha), dtype=float)
        except Exception as error:  # noqa: BLE001 (counted and reported)
            errors[label] = f"{type(error).__name__}: {error}"[:300]
            continue
        if isinstance(label, str):
            found[label][i] = value
        else:
            for name, row in zip(label, value.reshape(len(label), 2)):
                found[name][i] = row


def _replicate(job):
    # ``targets`` is None for every bound of ``_targets``; a study of
    # some of them alone (``test_coverage_gamma_lognormal``) names them.
    seed, name, data, method, targets = job
    dist = getattr(sp, name)
    levels = LEVELS[method]
    targets = targets or _targets(name, method)
    _, q = _truth(name)
    x = q[[0, 1, 3]]
    rng = np.random.default_rng(seed)
    found = {t: np.full((len(levels), 2), np.nan) for t in targets}
    errors: dict = {}
    more = {}
    if method == "bootstrap":
        more = {"n_boot": N_BOOT, "random_state": seed}
    elif method == "bca":
        more = {"n_boot": BCA_N_BOOT, "random_state": seed}
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        sample = _sample(name, data, rng)
        try:
            model = dist.fit(**sample)
        except Exception as error:  # noqa: BLE001 (counted and reported)
            return found, {"fit": f"{type(error).__name__}: {error}"[:300]}
        for p in dist.parameter_names:
            if f"param:{p}" not in targets:
                continue
            _call(
                found,
                errors,
                f"param:{p}",
                lambda a, p=p: model.param_cb(
                    p, alpha_ci=a, method=method, **more
                ),
                levels,
            )
        for on in ON:
            if f"{on}@{PROBS[0]}" not in targets:
                continue
            _call(
                found,
                errors,
                tuple(f"{on}@{p}" for p in PROBS),
                lambda a, on=on: model.cb(
                    x, on=on, alpha_ci=a, method=method, **more
                ),
                levels,
            )
        if f"quantile@{QUANTILES[0]}" in targets:
            _call(
                found,
                errors,
                tuple(f"quantile@{p}" for p in QUANTILES),
                lambda a: model.quantile_cb(
                    np.array(QUANTILES), alpha_ci=a, method=method, **more
                ),
                levels,
            )
        summaries = {
            "mean": lambda a: model.mean_cb(alpha_ci=a, method=method),
            "cs": lambda a: model.cs_cb(
                q[2] - q[1], q[1], alpha_ci=a, method=method
            ),
            "rmst": lambda a: model.rmst_cb(
                q[3], alpha_ci=a, method=method, **more
            ),
            "mrl": lambda a: model.mrl_cb(
                q[1], alpha_ci=a, method=method, **more
            ),
        }
        for label, bound in summaries.items():
            if label in targets:
                _call(found, errors, label, bound, levels)
    return found, errors


def _pool_size():
    return int(
        os.environ.get("SURPYVAL_CALIBRATION_POOL")
        or min(os.cpu_count() or 1, 4)
    )


def _seeds(name, data, method, reps, seed=SEED):
    key = [
        seed,
        list(FAMILIES).index(name),
        DATA.index(data),
        # (the BCa study draws the percentile study's samples)
        METHODS.index("bootstrap" if method == "bca" else method),
    ]
    children = np.random.SeedSequence(key).spawn(reps)
    return [int(s.generate_state(1)[0]) for s in children]


#: Covered at least as often as the level (see the module's docstring).
def _at_least(name, target):
    return FAMILIES[name].discrete and target.startswith("quantile@")


def _study(name, data, method, reps=None, targets=None, seed=SEED, tag=""):
    """Run a study; returns its cells (dicts) and the failures' lines.

    ``targets`` (every bound of ``_targets`` if None), ``seed`` and
    ``tag`` (which ends the name its cells are saved under) are another
    module's study of the same design."""
    reps = reps or _reps(name, method)
    jobs = [
        (s, name, data, method, targets)
        for s in _seeds(name, data, method, reps, seed)
    ]
    with process_pool(max_workers=_pool_size()) as pool:
        rows = list(pool.map(_replicate, jobs, chunksize=4))
    truth, _ = _truth(name)
    targets = targets or _targets(name, method)
    problems: dict = {}
    for _, errors in rows:
        for label, message in errors.items():
            key = label if isinstance(label, str) else label[0]
            count, _ = problems.get(key, (0, message))
            problems[key] = (count + 1, message)
    for key, (count, message) in problems.items():
        print(f"{name} {data} {method}: {key} raised in {count}: {message}")
    cells, bad = [], []
    for i, alpha in enumerate(LEVELS[method]):
        nominal = 1.0 - alpha
        tol = Z_TOL * rate_se(nominal, reps) + SLACK
        if smoke_run():
            tol = smoke_tolerance(nominal, reps, SLACK)
        pooled = []
        for target in targets:
            lower = np.array([found[target][i, 0] for found, _ in rows])
            upper = np.array([found[target][i, 1] for found, _ in rows])
            value = truth[target]
            coverage = float(np.mean((lower <= value) & (value <= upper)))
            cell = {
                "family": name,
                "method": method,
                "target": target,
                "censoring": data,
                "n": FAMILIES[name].n,
                "level": nominal,
                "reps": reps,
                "coverage": round(coverage, 4),
                "lower_miss": round(float(np.mean(value < lower)), 4),
                "upper_miss": round(float(np.mean(value > upper)), 4),
                "no_bound": round(
                    float(np.mean(np.isnan(lower) | np.isnan(upper))), 4
                ),
                "tolerance": round(tol, 4),
            }
            line = (
                "{family} {censoring} {method} {target} {level:.0%}: "
                "{coverage:.4f} (below {lower_miss:.4f}, above "
                "{upper_miss:.4f}, no bound {no_bound:.4f}; tolerance "
                "+/- {tolerance:.4f})"
            ).format(**cell)
            if smoke_run():
                line = "SMOKE " + line
            print(line)
            if _at_least(name, target):
                cell["rule"] = "at least"
                ok = coverage >= nominal - tol
            else:
                pooled.append(coverage)
                ok = abs(coverage - nominal) <= tol
            cell["ok"] = bool(ok)
            if not ok:
                bad.append(line)
            cells.append(cell)
        if not smoke_run():
            POOLED.append((nominal, pooled))
    _save(cells, f"{name}-{data}-{method}{tag}")
    return cells, bad


def _save(cells, name):
    """Write a study's cells to the directory named by
    ``SURPYVAL_CALIBRATION_CELLS``, if any (a machine-readable copy of
    the printed table)."""
    out = os.environ.get("SURPYVAL_CALIBRATION_CELLS")
    if out:
        with open(os.path.join(out, f"{name}.json"), "w") as handle:
            json.dump(cells, handle, indent=1)


# Known shortfalls, by (family, data, method): the reason, with the numbers
# and the issue, and the cells outside their tolerance on the first full
# run (5 December 2026) as (target, level, the coverage then). Each is a
# strict expected failure while exactly those cells are outside and none
# has fallen by more than its tolerance below its recorded coverage: never
# met by a change of seed, replicate count or tolerance. A recorded
# coverage of None is a cell decided by rounding (a design gap, see its
# reason), which has no such floor.
SHORTFALL: dict = {
    ("Weibull", "complete", "bootstrap"): (
        "property of the method (#1630): the textbook percentile case "
        "bootstrap (the maintainer's decision of 10 Dec 2026, DECISIONS.md) "
        "covered beta at 90% 0.8367, below the tolerance from 0.838 "
        "(misses 0.107 below, 0.057 above); its error in coverage is "
        "O(n^-1/2) (Hall 1992, section 3.5), and every cell of the design "
        "ran under nominal (pooled 0.868 / 0.927). Its BCa is "
        "test_bca_coverage",
        (("param:beta", 0.9, 0.8367),),
    ),
    ("Beta4", "complete", "wald"): (
        "property of the method (#1589): "
        "the Wald bounds on the parameters covered 0.827 (alpha), "
        "0.790 (beta), 0.680 (a) and 0.740 (b), every miss on the side of a"
        " narrower support and smaller shapes; alpha = 2 is on the edge of "
        "where an end of the support is a regular parameter, but that is "
        "not the whole story: b, whose shape beta = 3 is regular, covered "
        "no better than a. The bounds on the 21 functions covered 0.903 to "
        "0.963",
        (
            ("param:alpha", 0.95, 0.8267),
            ("param:beta", 0.95, 0.79),
            ("param:a", 0.95, 0.68),
            ("param:b", 0.95, 0.74),
        ),
    ),
    ("BetaGeometric", "right", "wald"): (
        "property of the method (#1588): "
        "the Wald mean_cb on right-censored data covered 0.893, "
        "every miss with the mean above the bound (0.107): the mean, (a + b"
        " - 1) / (a - 1), has a pole at a = 1 that a symmetric interval on "
        "its log does not follow; the likelihood-ratio bound covers 0.970 "
        "(other seeds)",
        (("mean", 0.95, 0.8933),),
    ),
    ("Exponential", "interval", "wald"): (
        "property of the method (#1587): "
        "the Wald bound on df is the delta method on its log, whose "
        "width goes to 0 where df is stationary in the parameter, as it "
        "nearly is at the median of a one-parameter family; df at the "
        "median covered 0.909 (0.085 with the truth below the bound, 0.006 "
        "above); the likelihood-ratio bound is nominal",
        (("df@0.5", 0.95, 0.909),),
    ),
    ("Exponential", "right", "wald"): (
        "property of the method (#1587): "
        "the Wald bound on df is the delta method on its log, whose "
        "width goes to 0 where df is stationary in the parameter, as it "
        "nearly is at the median of a one-parameter family; df at the "
        "median covered 0.908 (0.088 with the truth below the bound, 0.004 "
        "above); the likelihood-ratio bound is nominal",
        (("df@0.5", 0.95, 0.908),),
    ),
    ("Exponential", "truncated", "wald"): (
        "property of the method (#1587): "
        "the Wald bound on df is the delta method on its log, whose "
        "width goes to 0 where df is stationary in the parameter, as it "
        "nearly is at the median of a one-parameter family; df at the "
        "median covered 0.911 (0.08 with the truth below the bound, 0.009 "
        "above); the likelihood-ratio bound is nominal",
        (("df@0.5", 0.95, 0.911),),
    ),
    ("Gamma", "truncated", "wald"): (
        "property of the method (#1586): "
        "on left-truncated data the Wald bounds on the lower tail "
        "miss on one side at n = 100: quantile_cb(0.1) covered 0.905 (0.095"
        " with the truth below the bound, none above) and df at the 10% "
        "quantile 0.916 (0.067, 0.017); the likelihood-ratio bounds on the "
        "same design cover 0.953 and 0.980, and the Wald bounds 0.946 and "
        "0.939 at n = 400 (other seeds)",
        (
            ("df@0.1", 0.95, 0.916),
            ("quantile@0.1", 0.95, 0.905),
        ),
    ),
    ("Geometric", "complete", "wald"): (
        "property of the method (#1587): "
        "the Wald bound on df is the delta method on its log "
        "(logit), whose width goes to 0 where df is stationary in the "
        "parameter, as it nearly is at the median of a one-parameter "
        "family; df at the median covered 0.904 (0.093 with the truth below"
        " the bound, 0.003 above); the likelihood-ratio bound is nominal",
        (("df@0.5", 0.95, 0.904),),
    ),
    ("Geometric", "right", "wald"): (
        "property of the method (#1587): "
        "the Wald bound on df is the delta method on its log "
        "(logit), whose width goes to 0 where df is stationary in the "
        "parameter, as it nearly is at the median of a one-parameter "
        "family; df at the median covered 0.89 (0.107 with the truth below "
        "the bound, 0.003 above); the likelihood-ratio bound is nominal",
        (("df@0.5", 0.95, 0.89),),
    ),
    ("Poisson", "complete", "lr"): (
        "design gap, not a shortfall of the bound: the truth is at the "
        "mass's maximum (df at the median, 5, is the Poisson mass at its "
        "own mean, the largest value it takes over mu); the likelihood-"
        "ratio upper bound is that maximum to within an ulp or the search's"
        " tolerance, so the comparison is decided by rounding: covered "
        "0.1133 (0.8867 with the truth above the bound). Uninformative by "
        "the study's choice of truth, which stays as fixed; the comparison "
        "is left as it is",
        (("df@0.5", 0.95, None),),
    ),
    ("Poisson", "complete", "wald"): (
        "design gap, not a shortfall of the bound: the truth is at the "
        "mass's maximum (df at the median, 5, is the Poisson mass at its "
        "own mean, the largest value it takes over mu), so the estimate is "
        "never above it and the cell cannot show the level; the Wald bound "
        "covered 1.000 (tolerance to 0.981). Uninformative by the study's "
        "choice of truth, which stays as fixed",
        (("df@0.5", 0.95, 1.0),),
    ),
    ("Poisson", "right", "lr"): (
        "design gap, not a shortfall of the bound: the truth is at the "
        "mass's maximum (df at the median, 5, is the Poisson mass at its "
        "own mean, the largest value it takes over mu); the likelihood-"
        "ratio upper bound is that maximum to within an ulp or the search's"
        " tolerance, so the comparison is decided by rounding: covered 0.16"
        " (0.84 with the truth above the bound). Uninformative by the "
        "study's choice of truth, which stays as fixed; the comparison is "
        "left as it is",
        (("df@0.5", 0.95, None),),
    ),
    ("Poisson", "right", "wald"): (
        "design gap, not a shortfall of the bound: the truth is at the "
        "mass's maximum (df at the median, 5, is the Poisson mass at its "
        "own mean, the largest value it takes over mu), so the estimate is "
        "never above it and the cell cannot show the level; the Wald bound "
        "covered 1.000 (tolerance to 0.981). Uninformative by the study's "
        "choice of truth, which stays as fixed",
        (("df@0.5", 0.95, 1.0),),
    ),
    ("Rayleigh", "complete", "wald"): (
        "property of the method (#1587): "
        "the Wald bound on df is the delta method on its log, whose "
        "width goes to 0 where df is stationary in the parameter, as it "
        "nearly is at the median of a one-parameter family; df at the "
        "median covered 0.918 (0.079 with the truth below the bound, 0.003 "
        "above); the likelihood-ratio bound is nominal",
        (("df@0.5", 0.95, 0.918),),
    ),
    ("Rayleigh", "right", "wald"): (
        "property of the method (#1587): "
        "the Wald bound on df is the delta method on its log, whose "
        "width goes to 0 where df is stationary in the parameter, as it "
        "nearly is at the median of a one-parameter family; df at the "
        "median covered 0.906 (0.091 with the truth below the bound, 0.003 "
        "above); the likelihood-ratio bound is nominal",
        (("df@0.5", 0.95, 0.906),),
    ),
    ("Uniform", "complete", "bootstrap"): (
        "property of the method (#1585; the maintainer's decision of 10 Dec "
        "2026, DECISIONS.md): the case bootstrap is inconsistent at a "
        "Uniform's ends (Bickel and Freedman 1981): a resample repeats the "
        "sample's maximum (minimum) in about 63% of draws, so the refits "
        "never spread past the estimate's ends. The percentile intervals on "
        "a and b never hold the truth (0.000), and all 42 cells are outside "
        "tolerance, the central ones too (the median's 0.767 / 0.843, the "
        "restricted mean's 0.773 / 0.837), at any sample size. Kept, with "
        "a warning on every call (which _replicate ignores, as every "
        "warning); method='exact' and method='lr' are the Uniform's bounds",
        (
            ("param:a", 0.9, 0.0),
            ("param:b", 0.9, 0.0),
            ("sf@0.1", 0.9, 0.2967),
            ("sf@0.5", 0.9, 0.7667),
            ("sf@0.9", 0.9, 0.3233),
            ("ff@0.1", 0.9, 0.2967),
            ("ff@0.5", 0.9, 0.7667),
            ("ff@0.9", 0.9, 0.3233),
            ("Hf@0.1", 0.9, 0.2967),
            ("Hf@0.5", 0.9, 0.7667),
            ("Hf@0.9", 0.9, 0.3233),
            ("hf@0.1", 0.9, 0.01),
            ("hf@0.5", 0.9, 0.0),
            ("hf@0.9", 0.9, 0.0),
            ("df@0.1", 0.9, 0.01),
            ("df@0.5", 0.9, 0.0),
            ("df@0.9", 0.9, 0.0033),
            ("quantile@0.1", 0.9, 0.2967),
            ("quantile@0.5", 0.9, 0.7667),
            ("rmst", 0.9, 0.7733),
            ("mrl", 0.9, 0.0),
            ("param:a", 0.95, 0.0),
            ("param:b", 0.95, 0.0),
            ("sf@0.1", 0.95, 0.3167),
            ("sf@0.5", 0.95, 0.8433),
            ("sf@0.9", 0.95, 0.3733),
            ("ff@0.1", 0.95, 0.3167),
            ("ff@0.5", 0.95, 0.8433),
            ("ff@0.9", 0.95, 0.3733),
            ("Hf@0.1", 0.95, 0.3167),
            ("Hf@0.5", 0.95, 0.8433),
            ("Hf@0.9", 0.95, 0.3733),
            ("hf@0.1", 0.95, 0.0167),
            ("hf@0.5", 0.95, 0.0),
            ("hf@0.9", 0.95, 0.0),
            ("df@0.1", 0.95, 0.0167),
            ("df@0.5", 0.95, 0.0),
            ("df@0.9", 0.95, 0.0133),
            ("quantile@0.1", 0.95, 0.3167),
            ("quantile@0.5", 0.95, 0.8433),
            ("rmst", 0.95, 0.8367),
            ("mrl", 0.95, 0.0),
        ),
    ),
    ("Uniform", "complete", "lr"): (
        "property of the method (#1584): "
        "the likelihood-ratio bounds use the chi-square(1) critical "
        "value, but an end of the support's deviance is chi-square(2): the "
        "bounds on a and b covered 0.830 and 0.837 (1 - exp(-3.84 / 2) = "
        "0.853 in the limit), and the 21 cells 0.533 to 0.837",
        (
            ("param:a", 0.95, 0.83),
            ("param:b", 0.95, 0.8367),
            ("sf@0.1", 0.95, 0.8333),
            ("sf@0.5", 0.95, 0.8267),
            ("sf@0.9", 0.95, 0.8267),
            ("ff@0.1", 0.95, 0.8333),
            ("ff@0.5", 0.95, 0.8267),
            ("ff@0.9", 0.95, 0.8267),
            ("Hf@0.1", 0.95, 0.8333),
            ("Hf@0.5", 0.95, 0.8267),
            ("Hf@0.9", 0.95, 0.8267),
            ("hf@0.1", 0.95, 0.8367),
            ("hf@0.5", 0.95, 0.8367),
            ("hf@0.9", 0.95, 0.8367),
            ("df@0.1", 0.95, 0.5333),
            ("df@0.5", 0.95, 0.5333),
            ("df@0.9", 0.95, 0.5333),
            ("quantile@0.1", 0.95, 0.8333),
            ("quantile@0.5", 0.95, 0.8267),
            ("mean", 0.95, 0.8267),
            ("cs", 0.95, 0.8367),
        ),
    ),
}


class KnownShortfall(AssertionError):
    """Exactly the cells of ``SHORTFALL`` are outside their tolerance."""


def _cases(method):
    return [
        pytest.param(
            name,
            data,
            id=f"{name}-{data}",
            marks=(
                [
                    pytest.mark.xfail(
                        strict=True,
                        raises=KnownShortfall,
                        reason=SHORTFALL[(name, data, method)][0],
                    )
                ]
                if (name, data, method) in SHORTFALL
                else []
            ),
        )
        for name, data, study_method in _studies()
        if study_method == method
    ]


def _check(name, data, method):
    # Every cell is printed before any failure is raised, so a run's log
    # holds the whole table.
    cells, bad = _study(name, data, method)
    _judge(cells, bad, SHORTFALL.get((name, data, method)))


def _judge(cells, bad, shortfall):
    """Pass, fail, or raise ``KnownShortfall`` for a study's cells."""
    if smoke_run():
        # A smoke run (its cells judged by the smoke tolerance): any cell
        # outside it fails, except a known shortfall's own cells.
        listed = set()
        if shortfall is not None:
            listed = {(target, level) for target, level, _ in shortfall[1]}
        gross = [
            line
            for line, cell in zip(bad, [c for c in cells if not c["ok"]])
            if (cell["target"], cell["level"]) not in listed
        ]
        assert not gross, "\n".join(gross)
        return
    if shortfall is None:
        assert not bad, "\n".join(bad)
        return
    # A known shortfall is an expected failure only while exactly its
    # cells are outside their tolerance: another cell failing, or one of
    # them passing, fails the test.
    reason, known = shortfall
    listed = {(target, level) for target, level, _ in known}
    failed = {(c["target"], c["level"]) for c in cells if not c["ok"]}
    assert failed == listed, (
        f"the cells outside their tolerance are {sorted(failed)}, and the "
        f"known shortfall is {sorted(listed)}: a cell that now passes "
        "leaves SHORTFALL, and a new one is investigated.\n" + "\n".join(bad)
    )
    # A listed cell that has got worse is a failure too: its coverage
    # may not fall by more than its tolerance below what was recorded.
    now = {(c["target"], c["level"]): c for c in cells}
    worse = [
        "{} at {:.0%}: {:.4f}, recorded {:.4f} (tolerance {:.4f})".format(
            target, level, cell["coverage"], recorded, cell["tolerance"]
        )
        for target, level, recorded in known
        if recorded is not None
        for cell in [now[(target, level)]]
        if cell["coverage"] < recorded - cell["tolerance"]
    ]
    assert not worse, (
        "a known shortfall has got worse by more than its tolerance:\n"
        + "\n".join(worse)
    )
    raise KnownShortfall(reason)


@pytest.mark.parametrize("name, data", _cases("wald"))
def test_wald_coverage(name, data):
    _check(name, data, "wald")


@pytest.mark.parametrize("name, data", _cases("lr"))
def test_likelihood_ratio_coverage(name, data):
    _check(name, data, "lr")


@pytest.mark.parametrize("name, data", _cases("bootstrap"))
def test_bootstrap_coverage(name, data):
    _check(name, data, "bootstrap")


#: The BCa study's known shortfalls, as ``SHORTFALL``.
BCA_SHORTFALL: dict = {}


@pytest.mark.parametrize(
    "name, data",
    [
        pytest.param(
            name,
            data,
            id=f"{name}-{data}",
            marks=(
                [
                    pytest.mark.xfail(
                        strict=True,
                        raises=KnownShortfall,
                        reason=BCA_SHORTFALL[(name, data)][0],
                    )
                ]
                if (name, data) in BCA_SHORTFALL
                else []
            ),
        )
        for name, data in BCA_STUDIES
    ],
)
def test_bca_coverage(name, data):
    # method="bca" (#1630): the BCa interval on the percentile study's
    # samples and seeds, 1000 refits (BCA_N_BOOT). Fixed before its
    # first run.
    cells, bad = _study(name, data, "bca")
    _judge(cells, bad, BCA_SHORTFALL.get((name, data)))


# The probability models: (trials an observation, observations).
PROBABILITY = {"Bernoulli": (1, 100), "Binomial": (10, 20)}
PROBABILITY_P = 0.3
PROBABILITY_METHODS = ("exact", "wald", "lr", "jeffreys")
PROBABILITY_SLACK = 0.02


def _probability_fit(name, events):
    """A fit of ``name`` whose observations hold ``events`` events."""
    size, count = PROBABILITY[name]
    x = np.zeros(count, dtype=int)
    full, rest = divmod(events, size)
    x[:full] = size
    if rest:
        x[full] = rest
    if name == "Bernoulli":
        return sp.Bernoulli.fit(x)
    return sp.Binomial.fit(x, n_trials=np.full(count, size))


@pytest.mark.parametrize("name", list(PROBABILITY))
def test_probability_models(name):
    size, count = PROBABILITY[name]
    trials = size * count
    p = PROBABILITY_P
    weights = binom.pmf(np.arange(trials + 1), trials, p)
    bounds = np.full((len(PROBABILITY_METHODS), trials + 1, 2), np.nan)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        for events in range(trials + 1):
            if weights[events] < 1e-12:
                continue  # under 1e-10 of the coverage in all
            model = _probability_fit(name, events)
            for i, method in enumerate(PROBABILITY_METHODS):
                bounds[i, events] = model.param_cb("p", method=method)
    cells, bad = [], []
    for i, method in enumerate(PROBABILITY_METHODS):
        lower, upper = bounds[i, :, 0], bounds[i, :, 1]
        coverage = float(weights[(lower <= p) & (p <= upper)].sum())
        cell = {
            "family": name,
            "method": method,
            "target": "param:p",
            "censoring": "complete",
            "n": trials,
            "level": 0.95,
            "reps": None,
            "coverage": round(coverage, 4),
            "lower_miss": round(float(weights[p < lower].sum()), 4),
            "upper_miss": round(float(weights[p > upper].sum()), 4),
            "no_bound": 0.0,
            "tolerance": PROBABILITY_SLACK,
        }
        line = (
            "{family} {method} param_cb(p) 95%, exact coverage at "
            "{n} trials: {coverage:.4f} (below {lower_miss:.4f}, above "
            "{upper_miss:.4f})"
        ).format(**cell)
        print(line)
        if method == "exact":
            cell["rule"] = "at least"
            ok = coverage >= 0.95
        else:
            ok = abs(coverage - 0.95) <= PROBABILITY_SLACK
        cell["ok"] = bool(ok)
        if not ok:
            bad.append(line)
        cells.append(cell)
    _save(cells, f"{name}-probability")
    assert not bad, "\n".join(bad)


#: The registry's bound of a target's label (the part before its ``@``).
_SUMMARY_BOUND = {
    "quantile": "quantile_cb:qf",
    "mean": "mean_cb",
    "cs": "cs_cb",
    "rmst": "rmst_cb",
    "mrl": "mrl_cb:mrl",
}
_TEST_OF = {
    "wald": "test_wald_coverage",
    "lr": "test_likelihood_ratio_coverage",
    "bootstrap": "test_bootstrap_coverage",
    "bca": "test_bca_coverage",
}


def study_covers(name, data, method, targets):
    """What the study of ``name`` on ``data`` by ``method`` covers, from
    its targets' labels: the plain case, and on complete data the
    registry's complete one where it has it."""
    bounds = []
    for label in targets:
        head = label.split("@")[0]
        if head.startswith("param:"):
            bound = "param_cb"
        else:
            bound = f"cb:{head}" if head in ON else _SUMMARY_BOUND[head]
        if bound not in bounds:
            bounds.append(bound)
    complete = f"{name}[complete]"
    cases = (name, complete) if data == "complete" else (name,)
    return covers(
        f"{_TEST_OF[method]}[{name}-{data}]",
        tuple(c for c in cases if c == name or c in COMPLETE_CASES),
        tuple(bounds),
        method,
        f"{data} data",
    )


#: The registry's cases of complete data.
COMPLETE_CASES = (
    "Exponential[complete]",
    "Gumbel[complete]",
    "LogNormal[complete]",
    "Weibull[complete]",
)

#: The bounds this study covers (_covers.py), read from its own design.
COVERS = (
    *(
        study_covers(name, data, method, _targets(name, method))
        for name, data, method in _studies()
    ),
    *(
        study_covers(name, data, "bca", _targets(name, "bca"))
        for name, data in BCA_STUDIES
    ),
    *(
        covers(f"test_probability_models[{name}]", name, "param_cb", method)
        for name in PROBABILITY
        for method in PROBABILITY_METHODS
    ),
)
