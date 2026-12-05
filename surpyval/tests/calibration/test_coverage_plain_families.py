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
well, from the same refits, ``n_boot = 200``, the default). The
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
DasGupta, 2001), so the slack is 0.02, not 0.01.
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
from surpyval.tests.calibration._montecarlo import (
    POOLED,
    Z_TOL,
    process_pool,
    rate_se,
)

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/univariate/parametric/distributions/",
    "surpyval/univariate/parametric/discrete_fitter.py",
)

SEED = 20261205
SLACK = 0.01
N_BOOT = 200
PROBS = (0.1, 0.5, 0.9)
QUANTILES = (0.1, 0.5)
ON = ("sf", "ff", "Hf", "hf", "df")
METHODS = ("wald", "lr", "bootstrap")
DATA = ("complete", "right", "interval", "truncated")
REPS = {"wald": 1000, "lr": 300, "bootstrap": 300}
#: The Wald replicates of a ``slow`` family.
SLOW_REPS = 300
LEVELS = {"wald": (0.05,), "lr": (0.05,), "bootstrap": (0.10, 0.05)}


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
    seed, name, data, method = job
    dist = getattr(sp, name)
    levels = LEVELS[method]
    targets = _targets(name, method)
    _, q = _truth(name)
    x = q[[0, 1, 3]]
    rng = np.random.default_rng(seed)
    found = {t: np.full((len(levels), 2), np.nan) for t in targets}
    errors: dict = {}
    more = {}
    if method == "bootstrap":
        more = {"n_boot": N_BOOT, "random_state": seed}
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        sample = _sample(name, data, rng)
        try:
            model = dist.fit(**sample)
        except Exception as error:  # noqa: BLE001 (counted and reported)
            return found, {"fit": f"{type(error).__name__}: {error}"[:300]}
        for p in dist.parameter_names:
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
            _call(
                found,
                errors,
                tuple(f"{on}@{p}" for p in PROBS),
                lambda a, on=on: model.cb(
                    x, on=on, alpha_ci=a, method=method, **more
                ),
                levels,
            )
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


def _seeds(name, data, method, reps):
    key = [
        SEED,
        list(FAMILIES).index(name),
        DATA.index(data),
        METHODS.index(method),
    ]
    children = np.random.SeedSequence(key).spawn(reps)
    return [int(s.generate_state(1)[0]) for s in children]


#: Covered at least as often as the level (see the module's docstring).
def _at_least(name, target):
    return FAMILIES[name].discrete and target.startswith("quantile@")


def _study(name, data, method, reps=None):
    """Run a study; returns its cells (dicts) and the failures' lines."""
    reps = reps or _reps(name, method)
    jobs = [(s, name, data, method) for s in _seeds(name, data, method, reps)]
    with process_pool(max_workers=_pool_size()) as pool:
        rows = list(pool.map(_replicate, jobs, chunksize=4))
    truth, _ = _truth(name)
    targets = _targets(name, method)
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
        POOLED.append((nominal, pooled))
    _save(cells, f"{name}-{data}-{method}")
    return cells, bad


def _save(cells, name):
    """Write a study's cells to the directory named by
    ``SURPYVAL_CALIBRATION_CELLS``, if any (a machine-readable copy of
    the printed table)."""
    out = os.environ.get("SURPYVAL_CALIBRATION_CELLS")
    if out:
        with open(os.path.join(out, f"{name}.json"), "w") as handle:
            json.dump(cells, handle, indent=1)


# Known shortfalls, by (family, data, method): strict xfails that give
# the numbers and name the issue. Never met by a change of seed,
# replicate count or tolerance.
SHORTFALL: dict = {}


def _cases(method):
    return [
        pytest.param(
            name,
            data,
            id=f"{name}-{data}",
            marks=(
                [
                    pytest.mark.xfail(
                        strict=True, reason=SHORTFALL[(name, data, method)]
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
    _, bad = _study(name, data, method)
    assert not bad, "\n".join(bad)


@pytest.mark.parametrize("name, data", _cases("wald"))
def test_wald_coverage(name, data):
    _check(name, data, "wald")


@pytest.mark.parametrize("name, data", _cases("lr"))
def test_likelihood_ratio_coverage(name, data):
    _check(name, data, "lr")


@pytest.mark.parametrize("name, data", _cases("bootstrap"))
def test_bootstrap_coverage(name, data):
    _check(name, data, "bootstrap")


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
