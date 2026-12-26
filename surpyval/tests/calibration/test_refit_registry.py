"""Simulate and refit every registered model (#397).

The conformance registry (``surpyval/tests/conformance/registry.py``)
lists every public model kind with a fixture and a fit. Here each case
that can simulate from itself is taken through one loop:

1. the case's model fitted to its fixture is the truth;
2. ``reps`` data sets of ``n`` units (a few hundred) are drawn from it,
   with a fixed seed per case;
3. each is refitted by the case's own ``fit``;
4. two checks, at modest precision:

   - the mean estimate of each parameter is within ``Z_TOL / sqrt(reps)
     + slack`` standard deviations of the truth, the standard deviation
     being the spread of the estimates across the replicates
     (``_montecarlo.check_bias``; the model's own standard errors are
     principle 17's business, not this module's);
   - the mean refitted curve (``sf``, each cause's ``cif``, or the
     ``mcf`` / ``cif`` of a counting process) is within ``Z_TOL`` Monte
     Carlo standard errors plus ``curve_slack`` of the true curve at
     every point of a grid inside the data (5% to 95% of it), so its
     largest deviation, the sup norm, is bounded (:func:`check_curve`).

A likelihood term that is wrong but still "fits", and a simulator that
disagrees with its own model, both show up as a bias of several standard
deviations; a correct model's small-sample bias is within the slack
(``test_recovery`` explains the 0.2 for a maximum likelihood estimate).
For scale: refitting the ``Weibull[xcnt]`` draws with their delayed entry
ignored gives a shape bias of 1.44 standard deviations, and a Weibull
simulator 3% off in scale a bias of 1.04, against a tolerance of 0.5.

How each case's draws become data to refit -- the censoring, truncation,
covariate design, items or units -- is its :class:`Plan` in
:data:`PLANS`, keyed by the case name. The package's own simulators are
used wherever the model has one (``random``, ``random_data``, the
recurrent ``time_terminated_simulation_data``, the copula ``random``),
since whether they agree with their models is part of the question; a
model without one is drawn from by inverting its own survival function,
cumulative incidences or mean cumulative function (degradation readings
are simulated from the model's definition, since its ``random`` draws
lifetimes, not readings). Right censoring is
independent throughout: a unit's censoring time is the larger of two
further draws from its own distribution, which censors a third of the
units of a continuous model whatever its shape or support.

Semi- and non-parametric models (and those whose parameters change
meaning between data sets, like a spline's) have their curve checked
only. A parameter whose true value is on the boundary of its space (a
frailty variance or a restoration factor of 0, a repair efficiency of
1), or is an endpoint of the support (estimated by an extreme order
statistic, with a bias as large as its spread), is not held to the
bias rule; each plan's ``note`` says which and why. Every registered case
is either in :data:`PLANS` or in :data:`EXCLUDED` with a reason, which
``test_every_case_is_planned`` enforces.

Run with ``--run-calibration``. The whole module is about 20
CPU-minutes, the slowest cases (ARA, GeneralizedOneRenewal, MixtureModel,
RoystonParmar) one to two minutes each: five to six minutes with
``-n auto`` on four cores.
"""

import math
import warnings
import zlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pytest

from surpyval.recurrent import SplineNHPP
from surpyval.tests.calibration._covers import no_registered_bound
from surpyval.tests.calibration._montecarlo import (
    Z_TOL,
    check_bias,
    check_rate,
    smoke_mean_tolerance,
    smoke_reps,
    smoke_run,
)
from surpyval.tests.conformance import registry as reg

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py). It refits every
#: model the conformance registry can simulate from.
MODULES = (
    "surpyval/*.py",
    "surpyval/degradation/",
    "surpyval/diagnostics/",
    "surpyval/multistate/",
    "surpyval/recurrent/",
    "surpyval/univariate/",
)
#: The bounds this study covers (_covers.py).
COVERS = no_registered_bound(
    "each model's parameters recovered from its own data, not an interval's "
    "coverage"
)

CASE_BY_NAME = reg.CASE_BY_NAME


# ---------------------------------------------------------------------------
# The curve check
# ---------------------------------------------------------------------------
def check_curve(
    curves: np.ndarray,
    truth: np.ndarray,
    label: str,
    slack: float = 0.02,
) -> float:
    """The mean refitted curve against the true one, point by point.

    ``curves`` has one row per replicate and one column per grid point.
    At each point the mean over the replicates must be within ``Z_TOL``
    Monte Carlo standard errors (``sd / sqrt(reps)``) plus ``slack`` of
    the truth; ``slack`` allows for the O(1/n) bias of a smooth
    functional and for a step estimate read beside its step. Returns the
    sup norm of the mean curve's deviation.
    """
    curves = np.asarray(curves, dtype=float)
    truth = np.asarray(truth, dtype=float)
    reps = curves.shape[0]
    mean = curves.mean(axis=0)
    se = curves.std(axis=0, ddof=1) / math.sqrt(reps)
    tol = Z_TOL * se + slack
    if smoke_run():
        # a smoke run fails only a grossly wrong mean curve
        tol = smoke_mean_tolerance(se, reps, slack)
    gap = np.abs(mean - truth)
    worst = int(np.argmax(gap - tol))
    line = (
        "{} curve: sup |mean - truth| = {:.4f}; worst point {} of {}: "
        "{:.4f} against {:.4f} (tolerance +/- {:.4f})".format(
            label,
            float(gap.max()),
            worst,
            gap.size,
            mean[worst],
            truth[worst],
            tol[worst],
        )
    )
    print(line)
    assert np.isfinite(mean).all(), label + " curve: a refit gave NaN"
    assert (gap <= tol).all(), line
    return float(gap.max())


def check_params(
    estimates: np.ndarray,
    truth: np.ndarray,
    label: str,
    slack: float,
    recorded: Mapping[str, tuple[float, str]] | None = None,
) -> None:
    """``check_bias`` for the parameters that vary between refits; a
    parameter held fixed by the model (the unit scale of an accelerated
    life model, the ``n_trials`` of a Binomial, a point mass's location)
    must come back exactly."""
    est = np.asarray(estimates, dtype=float)
    truth = np.asarray(truth, dtype=float)
    fixed = np.isfinite(est).all(axis=0) & (np.ptp(est, axis=0) == 0)
    for k in np.flatnonzero(fixed):
        print(f"{label} [{k}] fixed at {est[0, k]:.6g}")
        assert np.isclose(
            est[0, k], truth[k], rtol=1e-9
        ), "{} [{}]: every refit gave {} against the true {}".format(
            label, k, est[0, k], truth[k]
        )
    if (~fixed).any():
        check_bias(
            est[:, ~fixed],
            truth[~fixed],
            label,
            slack=slack,
            recorded=recorded,
        )


# ---------------------------------------------------------------------------
# Plans
# ---------------------------------------------------------------------------
Draw = Callable[[np.random.Generator], dict]


@dataclass(frozen=True)
class Plan:
    """How one case is simulated, refitted and checked.

    ``simulate(case, truth, n)`` returns a function of a generator giving
    one data set (a dict for the case's ``fit``). ``params(model)`` is the
    parameter vector checked for bias (``None``: the curve only).
    ``curve(case, model, grid)`` and ``grid(case, truth, data)`` default
    to the interface's curve on a grid from the first data set's times.
    ``note`` names anything not checked, and why.
    """

    simulate: Callable[[Any, Any, int], Draw]
    n: int
    reps: int
    params: Callable[[Any], np.ndarray] | None = None
    curve: Callable[[Any, Any, np.ndarray], np.ndarray] | None = None
    grid: Callable[[Any, Any, dict], np.ndarray] | None = None
    # The true curve, when it is not ``curve`` of the truth.
    truth_curve: Callable[[Any, Any, np.ndarray], np.ndarray] | None = None
    slack: float = 0.2
    curve_slack: float = 0.02
    note: str = ""
    xfail: str = ""
    # The model simulated from, given the fixture's fit (the default).
    truth: Callable[[Any], Any] | None = None
    # The refit of one data set, given the truth too, when it is not the
    # case's own fit.
    fit: Callable[[Any, dict], Any] | None = None
    # Lines of the parameters' check known to miss (``check_bias``).
    recorded: Mapping[str, tuple[float, str]] | None = None


def _censor(t: np.ndarray, t1: np.ndarray, t2: np.ndarray) -> dict:
    """Right censoring of ``t`` at ``max(t1, t2)``: independent of ``t``,
    and a third of the units of a continuous model."""
    cens = np.maximum(t1, t2)
    # A unit that never fails (a step estimate that stops short of 0) is
    # censored; one censored at infinity, at the last finite time.
    out = (t > cens) | ~np.isfinite(t)
    x = np.where(out, cens, t)
    finite = np.isfinite(x)
    return {"x": np.where(finite, x, x[finite].max()), "c": out.astype(int)}


# --- univariate --------------------------------------------------------------
def _uni_censored(case, truth, n):
    def draw(rng):
        t = np.asarray(truth.random(3 * n), dtype=float).reshape(3, n)
        return _censor(*t)

    return draw


def _uni_plain(case, truth, n):
    return lambda rng: {"x": np.asarray(truth.random(n))}


def _uni_random_data(case, truth, n):
    # The model's own simulate-for-refit draw (#403): a unit that never
    # fails is right-censored after the last failure.
    def draw(rng):
        x, c, counts, _ = truth.random_data(n)
        return {"x": x, "c": c, "n": counts}

    return draw


def _np_censored(case, truth, n):
    # A step estimate's own sampler takes a generator.
    def draw(rng):
        t = truth.random(3 * n, random_state=rng).astype(float)
        return _censor(*t.reshape(3, n))

    return draw


def _step(truth) -> float:
    """The inspection interval of :func:`_xcnt`: a third of the median."""
    return float(np.ravel(truth.qf(np.array([0.5])))[0]) / 3.0


def _xcnt(sample, truth, n, rng):
    """Every kind of observation, with delayed entry.

    Four in ten units enter late (uniform up to the 20th percentile) and
    are seen only if they survive to entry; half the units are observed
    exactly, the rest at inspections a third of the median apart
    (interval censored, or left censored before the first inspection
    after entry); all are right censored as in :func:`_censor`, from
    their entry. ``sample(size, rng)`` draws from the model.
    """
    q20 = float(np.ravel(truth.qf(np.array([0.2])))[0])
    step = _step(truth)
    entry = np.where(rng.uniform(size=n) < 0.4, rng.uniform(0, q20, n), 0.0)
    t = sample(n, rng)
    while (t <= entry).any():
        redo = t <= entry
        t[redo] = sample(int(redo.sum()), rng)
    raw = np.maximum(sample(n, rng), sample(n, rng))
    # A lifetime a step estimate leaves beyond its last time is drawn as
    # inf: it is always censored, and a censoring time at infinity is
    # moved to the largest finite draw (as in :func:`_censor`).
    finite = np.r_[raw[np.isfinite(raw)], t[np.isfinite(t)]]
    cens = entry + np.where(np.isfinite(raw), raw, finite.max())
    exact = rng.uniform(size=n) < 0.5
    out = (t > cens) | ~np.isfinite(t)
    # (lo, hi] holds t even when t is on an inspection (a discrete model)
    lo = (np.ceil(t / step) - 1) * step
    hi = np.minimum(lo + step, cens)
    left = ~exact & ~out & (lo <= entry)
    inter = ~exact & ~out & ~left
    x = np.column_stack([t, t])
    x[out] = cens[out, None]
    x[left] = hi[left, None]
    x[inter] = np.column_stack([lo, hi])[inter]
    c = np.zeros(n, int)
    c[out], c[left], c[inter] = 1, -1, 2
    return {"x": x, "c": c, "tl": entry}


def _inspected(case, truth, n):
    """A point mass at T can only be fitted from censored data: each unit
    is inspected once, at a uniform time on (0, 2 T), and is found failed
    (left censored) or not (right censored)."""
    T = float(truth.params[0])

    def draw(rng):
        s = rng.uniform(0, 2 * T, n)
        t = np.asarray(truth.random(n), dtype=float)
        return {"x": s, "c": np.where(t <= s, -1, 1)}

    return draw


def _xcnt_parametric(case, truth, n):
    return lambda rng: _xcnt(
        lambda k, g: np.asarray(truth.random(k), dtype=float), truth, n, rng
    )


def _xcnt_turnbull(case, truth, n):
    return lambda rng: _xcnt(
        lambda k, g: truth.random(k, random_state=g).astype(float),
        truth,
        n,
        rng,
    )


def _lfp_counts(case, truth, n):
    """Warranty returns, as in the fixture: ``n`` units inspected monthly
    for 24 months, each failure counted in the month it falls in
    (interval censored) and the units still running at 24 months right
    censored there; most never fail (a limited failure population)."""
    months = np.arange(25.0)

    def draw(rng):
        t = np.asarray(truth.random(n, random_state=rng), dtype=float)
        failed = t[t <= months[-1]]
        counts = np.histogram(failed, bins=months)[0]
        seen = counts > 0
        lo, hi = months[:-1][seen], months[1:][seen]
        return {
            "x": np.r_[np.column_stack([lo, hi]), [[months[-1]] * 2]],
            "c": np.r_[np.full(lo.size, 2), 1],
            "n": np.r_[counts[seen], n - failed.size],
        }

    return draw


def _np_law(truth):
    """The law a step estimate's ``random`` draws from: its own jumps at
    the distinct observed values, and the rest (where the estimate stops
    short of 0) at ``inf`` -- which :func:`_censor` censors."""
    with np.errstate(all="ignore"):
        p = -np.diff(np.r_[1.0, truth.R])
    p = np.where(np.isfinite(p), p, 0.0)
    x, where = np.unique(truth.x, return_inverse=True)
    mass = np.bincount(where.ravel(), weights=p)
    return x, mass


def _np_truth(case, truth, grid):
    """What a step estimate refitted to draws of ``random`` converges to:
    the survival function of :func:`_np_law`, or, for Nelson-Aalen,
    ``exp`` of minus its cumulative hazard (the Fleming-Harrington
    correction for ties makes that estimate the product limit again)."""
    x, mass = _np_law(truth)
    after = np.clip(1.0 - np.cumsum(mass), 0.0, 1.0)
    if case.name == "NelsonAalen":
        with np.errstate(all="ignore"):
            after = np.exp(-np.cumsum(mass / (after + mass)))
    k = np.searchsorted(x, grid, side="right") - 1
    return np.where(k >= 0, after[np.maximum(k, 0)], 1.0)


def _inspection_grid(case, truth, data):
    """The inspection times inside the data: where interval-censored data
    identify a non-parametric estimate."""
    x = np.asarray(data["x"], dtype=float).ravel()
    lo, hi = np.quantile(x[np.isfinite(x)], [0.05, 0.95])
    step = _step(truth)
    return step * np.arange(np.ceil(lo / step), np.floor(hi / step) + 1)


def _parametric_params(model):
    out = list(np.atleast_1d(model.params))
    if model.offset:
        out = [model.gamma] + out
    if model.lfp:
        out.append(model.lfp_p)
    if model.zi:
        out.append(model.f0)
    return np.array(out, dtype=float)


def _mixture_params(model):
    # Components ordered by scale, so the labels cannot switch.
    order = np.argsort(model.params[:, 0])
    return np.r_[model.params[order].ravel(), model.w[order][0]]


# --- covariates: drawing at the fixture's rows ------------------------------
def _dense_grid(S: Callable[[np.ndarray], np.ndarray], scale: float, size):
    """A grid from where ``S`` is 1 to where it is 0 (to 1e-7), or to
    where it stops falling (a step estimate that stops short of 0)."""
    hi = scale
    for _ in range(80):
        s_hi, s_next = S(np.array([hi, 2.0 * hi]))
        if s_hi <= 1e-7 or s_next >= s_hi:
            break
        hi *= 2.0
    if S(np.array([0.0]))[0] >= 1.0 - 1e-9:
        return np.r_[0.0, np.geomspace(hi * 1e-7, hi, size)]
    lo = -scale
    for _ in range(80):
        if S(np.array([lo]))[0] >= 1.0 - 1e-7:
            break
        lo *= 2.0
    return np.linspace(lo, hi, size)


def _inverse(S, scale, step=False, size=6000):
    """The generalised inverse of a survival curve ``S``: ``u`` -> the
    first time ``S`` is at or below ``u`` (``inf`` if it never is).

    A continuous ``S`` is inverted by linear interpolation on a dense
    grid; a step function (``step``) by the first grid point at or below,
    so every draw of one step lands on the same time.
    """
    grid = _dense_grid(S, scale, size if not step else 40000)
    s = np.minimum.accumulate(np.asarray(S(grid), dtype=float))

    def inv(u):
        if step:
            k = np.searchsorted(-s, -u, side="left")
            return np.where(
                k < s.size, grid[np.minimum(k, s.size - 1)], np.inf
            )
        t = np.interp(u, s[::-1], grid[::-1])
        # A curve held above 0 is never at or below a smaller u
        return np.where(np.asarray(u) < s[-1], np.inf, t)

    return inv


def _design(case, n):
    """The fixture's covariate rows (and group or stratum labels),
    repeated to ``n`` rows; groups are renumbered per copy so each copy's
    groups are new ones."""
    d = case.data()
    copies = max(1, n // d["Z"].shape[0])
    out = {"Z": np.tile(d["Z"], (copies, 1))}
    for key in ("groups", "strata"):
        if key in d:
            labels = np.asarray(d[key])
            width = labels.max() + 1
            out[key] = np.concatenate(
                [labels + width * j for j in range(copies)]
                if key == "groups"
                else [labels] * copies
            )
    return out


def _regression(own_random, step=False, keep=None, positive=False, sf=None):
    """Draws at the fixture's rows, by the model's ``random`` where it
    has one, else by inverting its ``sf`` at each row (or ``sf(case,
    truth, t, row, kw)`` when given). ``keep(truth, Z)`` selects the rows
    to draw at. ``positive``: the draws are conditioned on a positive time
    and fitted as left truncated at 0 (see
    ``test_additive_hazards_random_below_zero``)."""

    def simulate(case, truth, n):
        design = _design(case, n)
        if keep is not None:
            rows = keep(truth, design["Z"])
            design = {k: v[rows] for k, v in design.items()}
        Z = design["Z"]
        strata = design.get("strata")
        keys = np.column_stack([Z, strata]) if strata is not None else Z
        unique, where = np.unique(keys, axis=0, return_inverse=True)
        where = where.ravel()
        scale = float(np.max(case.data()["x"]))
        samplers = []
        for key in unique:
            row = key[: Z.shape[1]]
            if own_random:
                samplers.append(
                    lambda size, g, row=row: _own_draws(
                        truth, size, row, positive
                    )
                )
                continue
            kw = {} if strata is None else {"stratum": key[-1]}

            def S(t, row=row, kw=kw):
                return (sf or _sf_at)(case, truth, t, row, kw)

            inv = _inverse(S, scale, step=step)
            samplers.append(lambda size, g, inv=inv: inv(g.uniform(size=size)))

        def draw(rng):
            t = np.empty((3, Z.shape[0]))
            for k, sample in enumerate(samplers):
                rows = where == k
                t[:, rows] = sample(3 * rows.sum(), rng).reshape(3, -1)
            out = {**design, **_censor(*t)}
            if positive:
                out["t"] = np.tile([0.0, np.inf], (Z.shape[0], 1))
            return out

        return draw

    return simulate


def _own_draws(truth, size, row, positive):
    """``size`` draws of the model's ``random`` at one covariate row,
    redrawing any at or below ``TINY`` when ``positive``."""
    t = np.asarray(truth.random(size, row[None, :])[0], dtype=float)
    while positive and (t <= TINY).any():
        low = t <= TINY
        t[low] = np.asarray(truth.random(int(low.sum()), row[None, :])[0])
    return t


# A draw of an additive-hazards model at or below this is redrawn when the
# draws are conditioned on a positive time.
TINY = 1e-9


def _sf_at(case, model, t, row, kw=None):
    """``sf`` of a covariate model at one row, over the times ``t``."""
    if kw:
        return np.asarray(model.sf(t, row, **kw), dtype=float)
    return np.asarray(reg.call(case, model, "sf", t, Z=row), dtype=float)


def _interpolated_odds(case, model, t, row, kw=None):
    """``sf`` of a semi-parametric proportional odds model at one row with
    its failure odds ``F / S`` interpolated linearly between their jumps
    (from 0 at time 0; held after the last). The odds at every row are the
    baseline's times a constant, so this is a proportional odds model
    still, with a continuous baseline: data drawn from it have no ties.
    (Drawn from the step function itself, 300 units share its 25 jump
    times, and the estimate's documented attenuation under heavy ties
    biases the refitted curve by up to 0.065 at its tail.)"""
    d = case.data()
    events = np.unique(np.asarray(d["x"])[np.asarray(d["c"]) == 0])
    s = _sf_at(case, model, events, row, kw)
    odds = np.interp(t, np.r_[0.0, events], np.r_[0.0, (1.0 - s) / s])
    return 1.0 / (1.0 + odds)


def _interpolated_odds_curve(case, truth, grid):
    # The true curve of a plan drawing from _interpolated_odds, in
    # default_curve's order.
    return np.concatenate(
        [_interpolated_odds(case, truth, grid, row) for row in _z_rows(case)]
    )


def _interpolated_residuals(case, model, t, row, kw=None):
    """``sf`` of a residual-Kaplan-Meier AFT model (Buckley-James, the
    rank-based AFT) at one row with its residual distribution made
    continuous: each atom's mass spread uniformly over the interval
    below it (the first over one mean spacing), so the residual survival
    is linear between ``(r_0 - spacing, 1)``, ``(r_0, S_0)``, ...,
    ``(r_K, S_K = 0)``. The coefficients are the model's, so this is an
    AFT model still, ``sf(t | Z) = S(log t + beta'Z)``, with a continuous
    error: data drawn from it have no ties. (Drawn from the step function,
    300 units share its 26 atoms, and the mean refitted curve, judged
    beside the steps, missed the rule on 4 to 6 of 12 seeds for each of
    the three models.) The plan, its seeds (the registry's, from the
    name), n = 300, 40 refits and the curve rule (3 Monte Carlo SE plus
    0.02) were written down before it was first run."""
    r = np.asarray(model._resid, dtype=float)
    S = np.asarray(model._resid_surv, dtype=float)
    spacing = (r[-1] - r[0]) / max(r.size - 1, 1) if r.size > 1 else 1.0
    knots = np.r_[r[0] - spacing, r]
    values = np.r_[1.0, S]
    t = np.asarray(t, dtype=float)
    lp = float(model._linear_predictor(np.empty(1), row)[0])
    with np.errstate(divide="ignore"):
        e = np.log(np.where(t > 0, t, 1.0)) + lp
    out = np.interp(e, knots, values, left=1.0, right=0.0)
    return np.where(t > 0, out, 1.0)


def _interpolated_residuals_curve(case, truth, grid):
    # The true curve of a plan drawing from _interpolated_residuals, in
    # default_curve's order.
    return np.concatenate(
        [
            _interpolated_residuals(case, truth, grid, row)
            for row in _z_rows(case)
        ]
    )


def _interpolated_hazard(case, model, t, row, kw=None):
    """``sf`` of a Cox model at one row with its cumulative hazard
    interpolated linearly between its jumps (from 0 at time 0; held after
    the last). Every row's cumulative hazard is the baseline's times a
    constant, so this is a Cox model still, with the fit's coefficients
    and a continuous baseline: data drawn from it have no ties, on which
    the likelihoods of a sampled cohort differ."""
    d = case.data()
    x = np.asarray(d["x"], dtype=float)
    events = np.unique(x[np.asarray(d["c"]) == 0] if "c" in d else x)
    H = -np.log(_sf_at(case, model, events, row, kw))
    return np.exp(-np.interp(t, np.r_[0.0, events], np.r_[0.0, H]))


def _interpolated_hazard_curve(case, truth, grid):
    """The true curve of the draws of :func:`_interpolated_hazard`, in
    :func:`default_curve`'s order of rows."""
    return np.concatenate(
        [_interpolated_hazard(case, truth, grid, row) for row in _z_rows(case)]
    )


def _case_cohort(case, truth, n):
    """A cohort of about ``n`` units from the fitted Cox model, of which a
    third (the fixture's share) at random are the subcohort; the fit is
    given the subcohort and every case."""
    cohort = _regression(own_random=False, sf=_interpolated_hazard)
    whole = cohort(case, truth, n)

    def draw(rng):
        d = whole(rng)
        size = d["x"].size
        sub = np.zeros(size, dtype=bool)
        sub[rng.choice(size, size // 3, replace=False)] = True
        keep = sub | (d["c"] == 0)
        out = {key: value[keep] for key, value in d.items()}
        return {**out, "subcohort": sub[keep], "cohort_size": size}

    return draw


def _nested_case_control(case, truth, n):
    """A cohort of about ``n`` units from the fitted Cox model, of which
    the fit is given each case with two others (as the fixture's) drawn at
    random from those at risk at its time, and how many were at risk."""
    cohort = _regression(own_random=False, sf=_interpolated_hazard)
    whole = cohort(case, truth, n)

    def draw(rng):
        d = whole(rng)
        x, unit, sets, size = d["x"], [], [], []
        for s, i in enumerate(np.flatnonzero(d["c"] == 0)):
            at = np.flatnonzero(x >= x[i])
            others = at[at != i]
            own = [i, *rng.choice(others, min(2, others.size), False)]
            unit += own
            sets += [s] * len(own)
            size += [at.size] * len(own)
        labels = np.array(sets)
        first = np.r_[True, np.diff(labels) > 0]
        return {
            "Z": d["Z"][unit],
            "case": first.astype(int),
            "sets": labels,
            "x": x[unit][first][labels],
            "at_risk": np.array(size),
        }

    return draw


def _positive_additive_rows(truth, Z):
    # An additive-hazards model is a distribution only where its hazard
    # h0(t) + beta'Z stays positive (documented; the registry excludes
    # "bounds" for it): the rows with beta'Z >= 0.
    beta = np.asarray(truth.params)[-Z.shape[1] :]
    return Z @ beta >= 0


def _frailty_params(model):
    # theta (the frailty variance) is last; see the plan's note.
    return np.asarray(model._param_vector(), dtype=float)[:-1]


# --- competing risks ---------------------------------------------------------
def _cif_rows(case, truth, rows, support):
    """Per cause, the cumulative incidence at ``support`` for each row."""
    out = []
    for row in rows:
        if case.interface == reg.CAUSES:
            row = None
        # FineGray has one cause of interest ("a"); see _cr below.
        events = case.events or (None,)
        cifs = [
            reg.call(case, truth, "cif", support, Z=row, event=e)
            for e in events
        ]
        out.append(np.maximum.accumulate(np.asarray(cifs, float), axis=1))
    return out


def _cr(case, truth, n):
    """Causes and times drawn from the model's cumulative incidences.

    For a step estimate the incidences jump at the fixture's times: a
    unit's time is the first at which the incidences' sum reaches a
    uniform, its cause chosen in proportion to the causes' jumps there;
    beyond their sum it has no event. A one-cause (Fine-Gray) model
    leaves the rest free: those units fail from the other cause at an
    exponential time with the median fixture time as mean.
    """
    d = case.data()
    support = np.unique(d["x"])
    with_Z = case.interface == reg.CAUSES_REGRESSION
    if with_Z:
        design = _design(case, n)
        rows, where = np.unique(design["Z"], axis=0, return_inverse=True)
        where = where.ravel()
    else:
        design, rows, where = {}, np.zeros((1, 1)), np.zeros(n, int)
    cifs = _cif_rows(case, truth, rows, support)
    causes = list(case.events) if case.events else ["a"]
    size = where.size

    def one(rng, count, cif):
        total = cif.sum(axis=0)
        assert total[-1] <= 1 + 1e-9, "cumulative incidences exceed one"
        u = rng.uniform(size=count)
        k = np.searchsorted(total, u, side="left")
        event = k < support.size
        k = np.minimum(k, support.size - 1)
        jumps = np.diff(np.column_stack([np.zeros(len(cif)), cif]), axis=1)
        p = jumps[:, k] / np.maximum(jumps[:, k].sum(axis=0), 1e-300)
        pick = (rng.uniform(size=count) > np.cumsum(p, axis=0)).sum(axis=0)
        t = np.where(event, support[k], np.inf)
        e = np.array([causes[min(j, len(causes) - 1)] for j in pick], object)
        if not case.events:
            # the other cause, free under a one-cause model
            other = rng.exponential(np.median(support), count)
            t = np.where(event, t, other)
            e = np.where(event, e, "b")
        return t, e

    def draw(rng):
        t = np.empty((3, size))
        e = np.empty(size, object)
        for j, cif in enumerate(cifs):
            rows_j = where == j
            m = int(rows_j.sum())
            draws = [one(rng, m, cif) for _ in range(3)]
            t[:, rows_j] = np.array([dr[0] for dr in draws])
            e[rows_j] = draws[0][1]
        cens = np.maximum(t[1], t[2])
        cens = np.where(np.isfinite(cens), cens, support[-1])
        out = t[0] > cens
        e[out] = None
        x = np.where(out, cens, t[0])
        return {"x": x, "e": e, **design}

    return draw


def _cr_entry(case, truth, n):
    """:func:`_cr` with delayed entry. Four in ten units enter late, at a
    uniform time up to the 20th percentile of the fixture's times, and
    are seen only if they are still under observation then (their event
    or censoring comes after their entry); units are drawn until ``n``
    have been seen."""
    base = _cr(case, truth, n)
    q20 = float(np.quantile(np.unique(case.data()["x"]), 0.2))

    def draw(rng):
        x, e, tl = np.empty(0), np.empty(0, object), np.empty(0)
        while x.size < n:
            d = base(rng)
            late = rng.uniform(size=n) < 0.4
            entry = np.where(late, rng.uniform(0, q20, n), 0.0)
            seen = d["x"] > entry
            x = np.r_[x, d["x"][seen]]
            e = np.r_[e, d["e"][seen]]
            tl = np.r_[tl, entry[seen]]
        return {"x": x[:n], "e": e[:n], "tl": tl[:n]}

    return draw


def _pcr(case, truth, n):
    # The model's own sampler: (time, cause) records.
    def draw(rng):
        rec = truth.random(3 * n, random_state=rng)
        t = np.asarray(rec["x"], float).reshape(3, n)
        e = np.asarray(rec["e"], object)[:n].copy()
        cens = np.maximum(t[1], t[2])
        out = t[0] > cens
        e[out] = None
        return {"x": np.where(out, cens, t[0]), "e": e}

    return draw


def _pcr_inspected(case, truth, n):
    """:func:`_pcr` with a third of the failures found at inspections, as
    in the fixture: the inspections are a third of the all-cause median
    apart, and such a failure is recorded with its cause in the window
    between the inspections around it (left censored before the first).
    Which failures are found at an inspection is a draw independent of
    their times."""
    base = _pcr(case, truth, n)
    step = _step(truth)

    def draw(rng):
        d = base(rng)
        return {
            **_inspected_rows(rng, d["x"], d["e"], step),
            "e": d["e"],
        }

    return draw


def _inspected_rows(rng, t, e, step) -> dict:
    """The rows ``x`` and ``c`` of failures and censorings at ``t`` where a
    third of the failures are found at inspections ``step`` apart."""
    failed = np.array([v is not None for v in e])
    found = failed & (rng.uniform(size=t.size) < 1 / 3)
    # (lo, hi] holds t
    lo = (np.ceil(t / step) - 1) * step
    hi = lo + step
    left = found & (lo <= 0)
    x = np.column_stack(
        [
            np.where(found & ~left, lo, np.where(left, hi, t)),
            np.where(found, hi, t),
        ]
    )
    c = np.where(found, np.where(left, -1, 2), np.where(failed, 0, 1))
    return {"x": x, "c": c}


def _cr_step(case, truth) -> float:
    """The inspection interval of :func:`_cr_inspected`: a third of the
    median of the times the step estimate jumps at."""
    return float(np.median(np.unique(case.data()["x"]))) / 3.0


def _cr_inspected(case, truth, n):
    """:func:`_cr` (draws from the step estimate's cumulative
    incidences) with a third of the failures found at inspections, as in
    the fixture: the inspections are :func:`_cr_step` apart, and such a
    failure is recorded with its cause in the window between the
    inspections around it (left censored before the first). Which
    failures are found at an inspection is a draw independent of their
    times."""
    base = _cr(case, truth, n)
    step = _cr_step(case, truth)

    def draw(rng):
        d = base(rng)
        t = d["x"]
        failed = np.array([v is not None for v in d["e"]])
        found = failed & (rng.uniform(size=n) < 1 / 3)
        # (lo, hi] holds t
        lo = (np.ceil(t / step) - 1) * step
        hi = lo + step
        left = found & (lo <= 0)
        x = np.column_stack(
            [
                np.where(found & ~left, lo, np.where(left, hi, t)),
                np.where(found, hi, t),
            ]
        )
        c = np.where(found, np.where(left, -1, 2), np.where(failed, 0, 1))
        return {"x": x, "c": c, "e": d["e"]}

    return draw


def _cr_inspection_grid(case, truth, data):
    """The inspection times of :func:`_cr_inspected` inside the data
    (5% to 95% of it): where the windows identify the estimate."""
    x = np.asarray(data["x"], dtype=float).ravel()
    lo, hi = np.quantile(x[np.isfinite(x)], [0.05, 0.95])
    step = _cr_step(case, truth)
    return step * np.arange(np.ceil(lo / step), np.floor(hi / step) + 1)


def _cr_step_truth(case, truth, grid):
    """The cumulative incidences :func:`_cr` draws from: each cause's
    incidence at the fixture's times, held between them."""
    support = np.unique(case.data()["x"])
    cif = _cif_rows(case, truth, np.zeros((1, 1)), support)[0]
    k = np.searchsorted(support, grid, side="right") - 1
    held = np.where(k >= 0, cif[:, np.maximum(k, 0)], 0.0)
    return np.concatenate(list(held))


def _pcrr(case, truth, n):
    # The model's own sampler, at each of the fixture's covariate rows:
    # (time, cause) records.
    design = _design(case, n)
    Z = design["Z"]
    rows, where = np.unique(Z, axis=0, return_inverse=True)
    where = where.ravel()

    def draw(rng):
        t = np.empty((3, Z.shape[0]))
        e = np.empty(Z.shape[0], object)
        for j, row in enumerate(rows):
            at = where == j
            m = int(at.sum())
            rec, _ = truth.random(3 * m, row[None, :], random_state=rng)
            t[:, at] = np.asarray(rec["x"], float).reshape(3, m)
            e[at] = np.asarray(rec["e"], object)[:m]
        cens = np.maximum(t[1], t[2])
        out = t[0] > cens
        e[out] = None
        return {"x": np.where(out, cens, t[0]), "e": e, **design}

    return draw


def _pcrr_inspected(case, truth, n):
    """:func:`_pcrr` with a third of the failures found at inspections, as
    in :func:`_pcr_inspected`, the inspections the same at every covariate
    row: a third of the smallest all-cause median among the rows apart."""
    base = _pcrr(case, truth, n)
    rows = np.unique(_design(case, n)["Z"], axis=0)
    step = float(np.min(truth.qf(0.5, rows))) / 3.0

    def draw(rng):
        d = base(rng)
        return {**d, **_inspected_rows(rng, d["x"], d["e"], step)}

    return draw


# --- moves between states on a clock that counts -----------------------------
def _state_paths(case, truth, n):
    # The model's own sampler: n units' paths from count 0 to 12, a
    # quarter of them at each of four covariate values, starting as the
    # fixture's units do.
    rows = np.array([[0.0], [0.25], [0.5], [1.0]])

    def draw(rng):
        d = truth.random(n // 4, rows, 12, 0, random_state=rng)
        return {**d, "transitions": list(truth.transitions.transitions)}

    return draw


def _state_paths_curve(case, model, grid):
    """The matrices of transition probabilities, at two covariate rows."""
    order = [model.states.index(s) for s in case.events]
    return np.concatenate(
        [
            model.transition_probabilities(grid, [z], 0)[:, order][
                :, :, order
            ].ravel()
            for z in (0.0, 1.0)
        ]
    )


def _pcr_params(model):
    return np.concatenate([model.models[k].params for k in model.causes])


# --- recurrent events --------------------------------------------------------
T_REC = 60.0  # the fixture's observation window


def _xicn(data) -> dict:
    return {"x": data.x, "i": data.i, "c": data.c, "n": data.n}


def _recurrent_own(case, truth, n):
    # The model's own time-terminated simulation; ``n`` is the items.
    def draw(rng):
        return _xicn(
            truth.time_terminated_simulation_data(
                T_REC, items=n, random_state=rng
            )
        )

    return draw


def _pi_own(case, truth, n):
    # The fixture's items have covariates 0, 1 and 0.5: n / 3 items each.
    levels = np.unique(case.data()["Z"])

    def draw(rng):
        parts = []
        for k, z in enumerate(levels):
            d = truth.time_terminated_simulation_data(
                T_REC, Z=[z], items=n // len(levels), random_state=rng
            )
            parts.append((d.x, d.i + 1000 * k, d.c, d.n, np.full(d.x.size, z)))
        x, i, c, counts, Z = (np.concatenate(p) for p in zip(*parts))
        return {"x": x, "i": i, "c": c, "n": counts, "Z": Z[:, None]}

    return draw


def _nhpp_events(rng, cif, t_end, items):
    """Event times of ``items`` NHPPs of cumulative intensity ``cif`` on
    [0, t_end], one list per item (the definition, as
    ``_montecarlo.simulate_nhpp``)."""
    grid = np.linspace(0.0, t_end, 20001)
    lam = np.maximum.accumulate(np.asarray(cif(grid), dtype=float))
    out = []
    for _ in range(items):
        m = rng.poisson(lam[-1])
        u = np.sort(rng.uniform(0, lam[-1], m))
        out.append(np.interp(u, lam, grid))
    return out


def _cause_events(case, truth):
    """Each cause's cumulative intensity: the model's own (parametric),
    or its MCF interpolated linearly through (0, 0) (a step cumulative
    intensity would put an item's events at one instant, which the xicn
    format refuses)."""
    if hasattr(truth, "mcf_hat") and not case.events:
        x, m = np.r_[0.0, truth.x], np.r_[0.0, truth.mcf_hat]
        return {None: lambda t: np.interp(t, x, m)}
    if case.name == "CauseSpecificMCF":
        out = {}
        for e in case.events:
            sub = truth.models[e]
            x, m = np.r_[0.0, sub.x], np.r_[0.0, sub.mcf_hat]
            out[e] = lambda t, x=x, m=m: np.interp(t, x, m)
        return out
    return {e: (lambda t, e=e: truth.cif(t, e)) for e in case.events}


def _interpolated_truth(case, truth, grid):
    """The linearly interpolated MCF the data are drawn from: the true
    curve of an MCF case, in :func:`default_curve`'s order."""
    return np.concatenate(
        [f(grid) for f in _cause_events(case, truth).values()]
    )


def _superposed(case, truth, n):
    """Items with one NHPP per cause, superposed, each closed by a
    censoring row at the window's end."""
    intensities = _cause_events(case, truth)

    def draw(rng):
        xs, ids, cs, es = [], [], [], []
        per_cause = {
            e: _nhpp_events(rng, cif, T_REC, n)
            for e, cif in intensities.items()
        }
        for k in range(n):
            times = [
                (t, e) for e, lists in per_cause.items() for t in lists[k]
            ]
            times.sort(key=lambda te: te[0])
            xs.extend([t for t, _ in times] + [T_REC])
            es.extend([e for _, e in times] + [None])
            ids.extend([k] * (len(times) + 1))
            cs.extend([0] * len(times) + [1])
        out = {
            "x": np.array(xs),
            "i": np.array(ids),
            "c": np.array(cs),
            "n": np.ones(len(xs), int),
        }
        if case.events:
            out["e"] = np.array(es, dtype=object)
        return out

    return draw


def _superposed_at_levels(case, truth, n):
    """As :func:`_superposed`, for causes with covariates: n / 3 items at
    each of the fixture's covariate values (0, 1 and 0.5), each cause's
    events drawn from its own cumulative intensity at that value."""
    levels = np.unique(case.data()["Z"])
    per_level = n // len(levels)

    def draw(rng):
        xs, ids, cs, es, zs = [], [], [], [], []
        for j, z in enumerate(levels):
            per_cause = {
                e: _nhpp_events(
                    rng,
                    lambda t, e=e, z=z: truth.cif(t, [z], e),
                    T_REC,
                    per_level,
                )
                for e in case.events
            }
            for k in range(per_level):
                times = [
                    (t, e) for e, lists in per_cause.items() for t in lists[k]
                ]
                times.sort(key=lambda te: te[0])
                xs.extend([t for t, _ in times] + [T_REC])
                es.extend([e for _, e in times] + [None])
                ids.extend([1000 * j + k] * (len(times) + 1))
                cs.extend([0] * len(times) + [1])
                zs.extend([z] * (len(times) + 1))
        return {
            "x": np.array(xs),
            "i": np.array(ids),
            "c": np.array(cs),
            "n": np.ones(len(xs), int),
            "e": np.array(es, dtype=object),
            "Z": np.array(zs)[:, None],
        }

    return draw


def _cause_pi_params(model):
    return np.concatenate(
        [np.asarray(model.models[e]._mle) for e in model.event_types]
    )


def _renewal_params(boundary: bool):
    # _mle is (restoration, alpha, beta); a restoration at its bound is
    # left out (see the plan's note).
    def params(model):
        mle = np.asarray(model._mle, dtype=float)
        return mle[1:] if boundary else mle

    return params


def _mcf_curve(items):
    # A renewal model's MCF is simulated: many items, a fixed seed.
    def curve(case, model, grid):
        return np.asarray(
            model.mcf(grid, items=items, random_state=1), dtype=float
        )

    return curve


def _mcf_regression_curve(items):
    # ... and with covariates, at each of the grid's covariate rows.
    def curve(case, model, grid):
        return np.concatenate(
            [
                np.asarray(
                    model.mcf(grid, z, items=items, random_state=1),
                    dtype=float,
                )
                for z in _z_rows(case)
            ]
        )

    return curve


def _cause_nhpp_params(model):
    return np.concatenate([model.models[e].params for e in model.event_types])


# --- degradation -------------------------------------------------------------
def _paths(case, truth, n):
    """``n`` units read at the fixture's times, their path parameters
    from the fitted population ``N(path_param_mean, path_param_cov)`` and
    the readings with the fitted measurement error."""
    if case.name == "InducedFailureDistribution":
        truth = reg.fitted(CASE_BY_NAME["DegradationAnalysis[linear]"])
    times = np.unique(case.data()["x"])
    mean = np.asarray(truth.path_param_mean, dtype=float)
    cov = np.asarray(truth.path_param_cov, dtype=float)
    w, v = np.linalg.eigh((cov + cov.T) / 2)
    root = v * np.sqrt(np.maximum(w, 0.0))
    sd = math.sqrt(truth.measurement_var)

    def draw(rng):
        theta = mean + rng.standard_normal((n, mean.size)) @ root.T
        x = np.tile(times, n)
        y = np.concatenate(
            [truth.path_model.path(times, *th) for th in theta]
        ) + rng.normal(0.0, sd, x.size)
        return {"x": x, "y": y, "i": np.repeat(np.arange(n), times.size)}

    return draw


def _path_params(model):
    return np.r_[
        model.path_param_mean,
        model.measurement_var,
        np.diag(model.path_param_cov),
    ]


N_INDUCED = 20000


def _induced_curve(case, model, grid):
    # The population life the path model induces (the pseudo-failure-time
    # Weibull is a summary of it, not the law the paths are drawn from).
    life = model.induced_life(n_samples=N_INDUCED, random_state=0)
    return np.asarray(life.sf(grid), dtype=float)


def _process(kind):
    """Units read at the fixture's times, with independent increments:
    Normal(mu dt, sigma^2 dt) for a Wiener process, Gamma(alpha dt, rate
    beta) for a gamma process."""

    def simulate(case, truth, n):
        times = np.unique(case.data()["x"])
        dt = np.diff(times)

        def draw(rng):
            if kind == "wiener":
                steps = rng.normal(
                    truth.mu * dt, truth.sigma * np.sqrt(dt), (n, dt.size)
                )
            else:
                steps = rng.gamma(
                    truth.alpha * dt, 1.0 / truth.beta, (n, dt.size)
                )
            y = np.column_stack([np.zeros(n), np.cumsum(steps, axis=1)])
            return {
                "x": np.tile(times, n),
                "y": y.ravel(),
                "i": np.repeat(np.arange(n), times.size),
            }

        return draw

    return simulate


def _destructive(case, truth, n):
    times = np.unique(case.data()["x"])
    x = np.repeat(times, n // times.size)

    def draw(rng):
        y = truth.degradation_quantile(rng.uniform(size=x.size), x)
        return {"x": x, "y": np.asarray(y, dtype=float)}

    return draw


def _destructive_params(model):
    return np.r_[model.beta, model.sigma]


def _quantile_grid(case, truth, data):
    # The data are readings, not lifetimes: the grid is the true life's
    # 5% to 95% quantiles.
    S = lambda t: np.asarray(truth.sf(t), dtype=float)  # noqa: E731
    if case.name == "InducedFailureDistribution":
        return truth.qf(np.linspace(0.05, 0.95, 10))
    inv = _inverse(S, float(np.max(case.data()["x"])))
    return inv(np.linspace(0.95, 0.05, 10))


# --- copulas -----------------------------------------------------------------
def _copula(case, truth, n):
    return lambda rng: {"x": truth.random(n, random_state=rng)}


def _copula_params(model):
    return np.r_[
        model.params, np.concatenate([m.params for m in model.margins])
    ]


def _copula_params_except(name):
    """:func:`_copula_params` without the copula parameter ``name`` (one
    whose true value is on the edge of its space; see the plan's note)."""

    def params(model):
        keep = [
            value
            for key, value in zip(model.parameter_names, model.params)
            if key != name
        ]
        margins = [m.params for m in model.margins]
        return np.r_[keep, np.concatenate(margins)]

    return params


def _copula_regression(case, truth, n):
    """Pairs at a load and a group drawn for each unit, the dependence's
    covariate the load, as in the fixture."""

    def draw(rng):
        load = np.round(rng.normal(size=n), 1)
        group = rng.binomial(1, 0.5, n).astype(float)
        options = {"Z": [load[:, None], group[:, None]]}
        if "Z_dependence" in case.call_kwargs:
            options["Z_dependence"] = load[:, None]
        x = truth.random(n, **options, random_state=rng)
        return {"x": x, "load": load, "group": group}

    return draw


def _copula_grid(case, truth, data):
    # Pairs of the margins' quartiles and median.
    q = np.quantile(data["x"], [0.25, 0.5, 0.75], axis=0)
    return np.array([[a, b] for a in q[:, 0] for b in q[:, 1]])


def _copula_grid_nd(case, truth, data):
    # Triples of the margins' quartiles and median (a copula of three
    # series).
    q = np.quantile(data["x"], [0.25, 0.5, 0.75], axis=0)
    return np.array(
        [[a, b, c] for a in q[:, 0] for b in q[:, 1] for c in q[:, 2]]
    )


# ---------------------------------------------------------------------------
# Curves and grids by interface
# ---------------------------------------------------------------------------
def _z_rows(case):
    return np.unique(case.Z, axis=0)[:3]


def default_curve(case, model, grid):
    """The case's survival-type curve on ``grid``: ``sf``; each cause's
    ``cif``; a counting process's ``mcf`` (or ``cif``); at up to three of
    the case's covariate rows for a covariate model."""
    face = case.interface
    if face == reg.BIVARIATE:
        return np.asarray(model.sf(grid, **case.call_kwargs), dtype=float)
    if face in (reg.COUNTING, reg.COUNTING_REGRESSION):
        fname = "mcf" if "mcf" in case.functions else "cif"
    elif face in (reg.CAUSES, reg.COUNTING_CAUSES):
        fname = case.event_functions[0]
    elif face == reg.CAUSES_REGRESSION:
        fname = "cif"
    else:
        fname = "sf"
    rows = _z_rows(case) if face in reg.WITH_COVARIATES else [None]
    events = case.events if fname in case.event_functions else (None,)
    out = [
        np.asarray(reg.call(case, model, fname, grid, Z=row, event=e), float)
        for row in rows
        for e in events
    ]
    return np.concatenate(out)


def default_grid(case, truth, data):
    """Ten points from the 5th to the 95th percentile of the first data
    set's observed times (its window, for a counting process)."""
    if case.interface in (
        reg.COUNTING,
        reg.COUNTING_REGRESSION,
        reg.COUNTING_CAUSES,
    ):
        return np.linspace(0.05 * T_REC, 0.95 * T_REC, 10)
    x = np.asarray(data["x"], dtype=float).ravel()
    x = x[np.isfinite(x)]
    grid = np.quantile(x, np.linspace(0.05, 0.95, 10))
    if not case.continuous:
        grid = np.unique(np.round(grid))
    return grid


# ---------------------------------------------------------------------------
# The plan of every case
# ---------------------------------------------------------------------------
_CENSORED = Plan(_uni_censored, 300, 100, params=_parametric_params)
_ENDPOINTS = (
    "the support's endpoints are estimated by extreme order statistics, "
    "whose bias is as large as their spread (O(1/n) both), so they are "
    "not held to the bias rule"
)

PLANS: dict[str, Plan] = {}
for _name in (
    "Weibull",
    "Exponential",
    "Gamma",
    "LogNormal",
    "LogLogistic",
    "ExpoWeibull",
    "Rayleigh",
    "Normal",
    "Gumbel",
    "GumbelLEV",
    "Logistic",
    "Beta",
    "ConformanceGompertz",
    "BirnbaumSaunders",
    "Poisson",
    "Geometric",
    "NegativeBinomial",
    "DiscreteWeibull",
    "Discretize(Weibull)",
):
    PLANS[_name] = _CENSORED
PLANS["ConformanceGompertz"] = Plan(
    _uni_censored, 300, 40, params=_parametric_params
)
# Models added with a simulator of their own (``random``) and a fixture
# fitted to censored data: planned like the other univariate models, 40
# refits (as ConformanceGompertz) because their fits are slower.
for _name in (
    "GeneralizedGamma",
    "Gompertz",
    "InverseGaussian",
    "GeneralizedF",
):
    PLANS[_name] = Plan(_uni_censored, 300, 40, params=_parametric_params)
PLANS["Uniform"] = Plan(
    _uni_plain,
    300,
    100,
    note=_ENDPOINTS
    + " (complete data: the MLE refuses censored values, #460)",
)
PLANS["Beta4"] = Plan(
    _uni_censored,
    300,
    40,
    note="the curve only: " + _ENDPOINTS + "; and the fixture's alpha is "
    "1 (a density positive at a), so alpha and beta are estimated jointly "
    "with a and inherit their bias (1.5 and 1.2 sd at n = 300)",
)
PLANS["BetaGeometric"] = Plan(_uni_censored, 300, 100)
PLANS["Hypoexponential"] = Plan(
    _uni_censored,
    300,
    60,
    note="the curve only: the fixture's two rates are equal (an Erlang), "
    "and a fit reports its rates in order, slowest first, so each "
    "estimate is the smaller or larger of two and biased away from a "
    "common truth by construction",
)
for _name in ("Binomial", "Bernoulli", "FixedEventProbability"):
    PLANS[_name] = Plan(_uni_plain, 300, 100, params=_parametric_params)
PLANS["ExactEventTime"] = Plan(_inspected, 300, 100, params=_parametric_params)
for _base in ("Weibull", "Exponential", "Gamma", "LogNormal"):
    for _variant in ("offset", "lfp", "zi"):
        PLANS[f"{_base}[{_variant}]"] = Plan(
            _uni_random_data, 300, 60, params=_parametric_params
        )
# A threshold (offset) where the density is positive or has a shape
# below 2 is an endpoint too (Smith 1985): Exponential and Weibull with
# the fixture's shape of 1.79. Gamma (shape 4) and LogNormal are regular.
for _base in ("Weibull", "Exponential"):
    PLANS[f"{_base}[offset]"] = Plan(
        _uni_random_data,
        300,
        60,
        params=lambda m: np.asarray(m.params, dtype=float),
        note="gamma: " + _ENDPOINTS + " (a threshold whose density is "
        "positive, or of shape < 2, is non-regular)",
    )
PLANS["Weibull[xcnt]"] = Plan(
    _xcnt_parametric, 300, 100, params=_parametric_params
)
# Probability-plotting fits (how="MPP"), a closed-form regression on the
# plotting positions: refitted as the maximum-likelihood fits are, on the
# same censored draws (their pivotal bounds' coverage is
# calibration/test_coverage_pivotal.py's business).
for _base in ("Weibull", "LogNormal"):
    PLANS[f"{_base}[MPP]"] = _CENSORED
# A cure fraction written another way: drawn and refitted as the
# limited-failure models above
PLANS["PromotionTime(Weibull)"] = Plan(
    _uni_random_data, 300, 60, params=_parametric_params
)
# The fixture's 1000 units, 3% of which fail within the 24 months
PLANS["Weibull[lfp-counts]"] = Plan(
    _lfp_counts, 1000, 100, params=_parametric_params
)
_RENORMALISED = (
    "random() draws the estimate's own law, with the mass it leaves "
    "beyond its last time at inf (censored here), so the true curve is "
    "the estimate's sf"
)
for _name in ("KaplanMeier", "NelsonAalen", "FlemingHarrington"):
    PLANS[_name] = Plan(
        _np_censored, 300, 100, truth_curve=_np_truth, note=_RENORMALISED
    )
PLANS["Turnbull"] = Plan(
    _xcnt_turnbull,
    300,
    60,
    grid=_inspection_grid,
    truth_curve=_np_truth,
    note=_RENORMALISED + "; read at the inspection times, where interval "
    "censored data identify it",
)
PLANS["MixtureModel"] = Plan(_uni_censored, 300, 60, params=_mixture_params)
PLANS["RoystonParmar"] = Plan(
    _uni_censored,
    300,
    60,
    note="the spline's knots are placed at the data's quantiles, so its "
    "coefficients mean something else in every refit: the curve only",
)

# Regression: n = 300 is the fixture's 30 covariate rows ten times.
_REG_N, _REG_REPS = 300, smoke_reps(40)
_REAL_LINE = ("Normal", "Gumbel", "Logistic")
for _kind in ("PH", "AFT", "PO", "AH"):
    for _base in reg.BASELINES:
        PLANS[_base + _kind] = Plan(
            _regression(
                own_random=_kind in ("PH", "AH"),
                keep=_positive_additive_rows if _kind == "AH" else None,
                positive=_kind == "AH" and _base in _REAL_LINE,
            ),
            _REG_N,
            _REG_REPS,
            params=lambda m: np.asarray(m.params, dtype=float),
            note=(
                "drawn at the fixture's rows where beta'Z >= 0 only: "
                "elsewhere the fitted hazard h0(t) + beta'Z is negative "
                "early on (documented), so the model is not a distribution"
                + (
                    "; conditioned on t > 0 and fitted as left truncated "
                    "there (see test_additive_hazards_random_below_zero)"
                    if _base in _REAL_LINE
                    else ""
                )
                if _kind == "AH"
                else ""
            ),
        )
for _name in ("RoystonParmarPH", "RoystonParmarPO"):
    PLANS[_name] = Plan(
        _regression(own_random=False),
        _REG_N,
        _REG_REPS,
        params=lambda m: np.asarray(m.params, dtype=float)[-2:],
        note="each refit places its own knots, so its spline coefficients "
        "are of a different basis: the covariate coefficients only",
    )
# Lives in whole counts: the model's own random at each fixture row.
# With the free baseline (one coefficient per count) a count no refit has
# at risk is left out of that refit, so only the covariate coefficients
# are held to the bias rule; with the constant baseline every parameter.
PLANS["DiscreteTimeRegression"] = Plan(
    _regression(own_random=True),
    _REG_N,
    _REG_REPS,
    params=lambda m: np.asarray(m.beta, dtype=float),
    note="the free baseline's per-count coefficients change with the "
    "counts each refit reaches: the covariate coefficients only",
)
PLANS["DiscreteTimeRegression[logit,constant]"] = Plan(
    _regression(own_random=True),
    _REG_N,
    _REG_REPS,
    params=lambda m: np.asarray(m.params, dtype=float),
)
for _kind in ("PH", "PO"):
    # A discrete baseline: lives in whole counts, by the model's own random
    PLANS[f"{_kind}[DiscreteWeibull]"] = Plan(
        _regression(own_random=True),
        _REG_N,
        _REG_REPS,
        params=lambda m: np.asarray(m.params, dtype=float),
    )
for _base in reg.DISTRIBUTIONAL_BASELINES:
    # The model's own random: each row's distribution's quantile function
    PLANS[_base + "Distributional"] = Plan(
        _regression(own_random=True),
        _REG_N,
        _REG_REPS,
        params=lambda m: np.asarray(m.params, dtype=float),
    )
for _base in reg.CURE_LATENCIES:
    # The model's own random: a unit that never fails is drawn as inf,
    # and censored at the last finite time
    PLANS[_base + "MixtureCure"] = Plan(
        _regression(own_random=True),
        _REG_N,
        _REG_REPS,
        params=lambda m: np.asarray(m.params, dtype=float),
    )
for _base in reg.CURE_LATENCIES:
    # The model's own random: a unit that never fails (no latent cause)
    # is drawn as inf, and censored at the last finite time
    PLANS[_base + "PromotionTimeCure"] = Plan(
        _regression(own_random=True),
        _REG_N,
        _REG_REPS,
        params=lambda m: np.asarray(m.params, dtype=float),
    )
for _base in reg.CURE_LATENCIES:
    # The model's own random: a unit dead on arrival is drawn as 0
    PLANS[_base + "ZeroInflated"] = Plan(
        _regression(own_random=True),
        _REG_N,
        _REG_REPS,
        params=lambda m: np.asarray(m.params, dtype=float),
    )


def _equivalence_draw(case, truth, n):
    # The model's own random, at usage rates resampled from the fixture's
    # (each unit's second clock per unit of the first); censored on the
    # first clock by two further lives at the same rate, and the second
    # clock read at the same rate.
    d = case.data()
    rates = np.asarray(d["x2"], dtype=float) / np.asarray(d["x"], dtype=float)

    def draw(rng):
        rate = rng.choice(rates, n)
        t = np.vstack(
            [truth.random(n, rate=rate, random_state=rng)[0] for _ in "abc"]
        )
        out = _censor(*t)
        out["x2"] = rate * out["x"]
        return out

    return draw


for _base in reg.CURE_LATENCIES:
    PLANS[_base + "Equivalence"] = Plan(
        _equivalence_draw,
        _REG_N,
        _REG_REPS,
        params=lambda m: np.asarray(m.params, dtype=float),
    )


def _equivalence_covariates_draw(case, truth, n):
    # As _equivalence_draw, with a row of the fixture's covariates to each
    # unit.
    d = case.data()
    rates = np.asarray(d["x2"], dtype=float) / np.asarray(d["x"], dtype=float)
    rows = np.asarray(d["Z"], dtype=float)

    def draw(rng):
        rate, Z = rng.choice(rates, n), rows[rng.integers(0, len(rows), n)]
        t = [truth.random(n, rate, random_state=rng, Z=Z)[0] for _ in "abc"]
        out = _censor(*np.vstack(t))
        out["x2"], out["Z"] = rate * out["x"], Z
        return out

    return draw


PLANS["WeibullEquivalence[covariates]"] = Plan(
    _equivalence_covariates_draw,
    _REG_N,
    _REG_REPS,
    params=lambda m: np.asarray(m.params, dtype=float),
)


def _service_draw(case, truth, n):
    # The model's own random, at intervals between services drawn from
    # 1, 2, 4 and 7, as the fixture's; censored by two further lives at the
    # same interval, and serviced up to then.
    def draw(rng):
        gap = rng.choice([1.0, 2.0, 4.0, 7.0], n)
        t = np.vstack([truth.random(n, gap, random_state=rng) for _ in "abc"])
        out = _censor(*t)
        out["services"] = [np.arange(g, x, g) for g, x in zip(gap, out["x"])]
        return out

    return draw


for _base in reg.CURE_LATENCIES:
    PLANS[_base + "ServiceAgeing"] = Plan(
        _service_draw,
        _REG_N,
        _REG_REPS,
        params=lambda m: np.asarray(m.params, dtype=float),
    )
PLANS["WeibullServiceAgeing[power]"] = Plan(
    _service_draw,
    _REG_N,
    _REG_REPS,
    # (p is held)
    params=lambda m: np.asarray(m.params[:-1], dtype=float),
)
for _lm in reg.LIFE_MODELS + reg.DUAL_LIFE_MODELS + ("GeneralLogLinear",):
    PLANS[f"WeibullAL[{_lm}]"] = Plan(
        _regression(own_random=True),
        _REG_N,
        _REG_REPS,
        params=lambda m: np.asarray(m.params, dtype=float),
    )
PLANS["NormalAL[GeneralLinear]"] = Plan(
    _regression(own_random=True),
    _REG_N,
    _REG_REPS,
    params=lambda m: np.asarray(m.params, dtype=float),
)
_NO_FRAILTY = (
    "the fixture's frailty variance is 0, on its boundary: the data are "
    "drawn from the (then frailty-free) sf"
)
for _name in (
    "WeibullFrailty",
    "ExponentialFrailty",
    "GammaFrailty",
    "LogNormalFrailty",
    "WeibullFrailty[lognormal]",
    "WeibullFrailty[inverse_gaussian]",
    "WeibullFrailty[positive_stable]",
):
    PLANS[_name] = Plan(
        _regression(own_random=False),
        _REG_N,
        _REG_REPS,
        params=_frailty_params,
        note=_NO_FRAILTY + ", and theta, whose estimate has a mass at 0 and "
        "is biased upwards by design, is not held to the bias rule",
    )
_SEMI = "semi-parametric: the curve only"
for _name in ("CoxPH", "CoxPH[strata]"):
    PLANS[_name] = Plan(
        _regression(own_random=False, step=True),
        _REG_N,
        _REG_REPS,
        note=_SEMI,
    )
# Cox fits to a sample of a cohort: a cohort of 900 drawn from the fit and
# sampled as the fixture was, so the coefficients are what is estimated
# (their only recovery from simulated samples; the coverage of the curves'
# bounds is calibration/test_coverage_cox_sampled.py's).
for _name, _sample in (
    ("CoxPH[case-cohort]", _case_cohort),
    ("CoxPH[nested case-control]", _nested_case_control),
):
    PLANS[_name] = Plan(
        _sample,
        900,
        _REG_REPS,
        params=lambda m: np.asarray(m.params, dtype=float),
        truth_curve=_interpolated_hazard_curve,
        note="a cohort drawn with the cumulative hazard interpolated "
        "linearly between its jumps, a Cox model with a continuous "
        "baseline (see _interpolated_hazard), and then sampled",
    )
# The residual-Kaplan-Meier AFT models: drawn from the fixture's fit with
# its residual distribution made continuous (see _interpolated_residuals).
for _name in ("BuckleyJames", "RankAFT", "RankAFT[logrank]"):
    PLANS[_name] = Plan(
        _regression(own_random=False, sf=_interpolated_residuals),
        _REG_N,
        _REG_REPS,
        truth_curve=_interpolated_residuals_curve,
        note=_SEMI + "; drawn with the residual distribution interpolated "
        "linearly between its atoms, an AFT model with a continuous error "
        "(see _interpolated_residuals)",
    )
PLANS["ProportionalOdds"] = Plan(
    _regression(own_random=False, sf=_interpolated_odds),
    _REG_N,
    _REG_REPS,
    truth_curve=_interpolated_odds_curve,
    note=_SEMI + "; drawn with the baseline odds interpolated linearly "
    "between their jumps, a proportional odds model with no ties (see "
    "_interpolated_odds)",
)
for _name in (
    "CoxFrailty",
    "CoxFrailty[inverse_gaussian]",
    "CoxFrailty[positive_stable]",
    "CoxMixedEffects",
):
    PLANS[_name] = Plan(
        _regression(own_random=False, step=True),
        _REG_N,
        _REG_REPS,
        note=_SEMI + "; " + _NO_FRAILTY,
    )

for _name in ("CompetingRisks[Nelson-Aalen]", "CompetingRisks[Kaplan-Meier]"):
    PLANS[_name] = Plan(_cr, 300, 60)
PLANS["CompetingRisks[tl]"] = Plan(_cr_entry, 300, 60)
PLANS["ParametricCompetingRisks"] = Plan(_pcr, 300, 60, params=_pcr_params)
PLANS["ParametricCompetingRisksRegression"] = Plan(
    _pcrr, 300, 60, params=_pcr_params
)
# (one covariate and a free baseline: as DiscreteTimeRegression above, only
# the covariate coefficients are held to the bias rule)
PLANS["DiscreteTimeCompetingRisks"] = Plan(
    _pcrr, 300, 60, params=lambda m: np.asarray(m.beta, dtype=float).ravel()
)
PLANS["DiscreteTimeCompetingRisks[logit,constant]"] = Plan(
    _pcrr, 300, 60, params=lambda m: np.asarray(m.params, dtype=float)
)
for _name in ("", "[logit,log,reset]"):
    PLANS["DiscreteTimeMultiState" + _name] = Plan(
        _state_paths,
        300,
        60,
        params=lambda m: np.asarray(m.params, dtype=float),
        curve=_state_paths_curve,
    )
PLANS["DiscreteTimeMultiState[free]"] = Plan(
    _state_paths,
    300,
    60,
    params=lambda m: np.asarray(m.betas, dtype=float).ravel(),
    curve=_state_paths_curve,
)
PLANS["ParametricCompetingRisks[interval]"] = Plan(
    _pcr_inspected, 300, 60, params=_pcr_params
)
PLANS["ParametricCompetingRisksRegression[interval]"] = Plan(
    _pcrr_inspected, 300, 60, params=_pcr_params
)
PLANS["CompetingRisks[interval]"] = Plan(
    _cr_inspected,
    300,
    60,
    grid=_cr_inspection_grid,
    truth_curve=_cr_step_truth,
    note="drawn from the step estimate's own cumulative incidences; read "
    "at the inspection times, where interval censored data identify it",
)
for _name in (
    "CompetingRisksProportionalHazards[Cox]",
    "CompetingRisksProportionalHazards[Fine-Gray]",
    "FineGray",
):
    PLANS[_name] = Plan(_cr, 300, 40, note=_SEMI)

# Recurrent events: n is the number of items, observed over [0, 60].
for _name in (
    "HPP",
    "CrowAMSAA",
    "Duane",
    "CoxLewis",
    "GoelOkumoto",
    "YamadaDelayedS",
    "InflectionS",
    "MusaOkumoto",
    "RayleighDefects",
    # Goel-Okumoto on another clock (testing effort, a change at tau):
    # the fitted model's own simulation runs on its clock
    "EffortClock",
    "ChangePoint",
):
    PLANS[_name] = Plan(
        _recurrent_own, 40, 100, params=lambda m: np.asarray(m.params)
    )
# A spline's coefficients mean the same thing only on the same knots, and a
# fit places its own at its data's failures. Compared across knots they
# were off by 1.4 and 1.5 standard deviations (200 replicates), and by 0.15
# at most with the knots held (400).
PLANS["SplineNHPP"] = Plan(
    _recurrent_own,
    40,
    100,
    params=lambda m: np.asarray(m.params),
    fit=lambda truth, d: SplineNHPP(knots=truth.dist.knots).fit(**d),
    note="each refit is given the simulated model's knots, on which its "
    "coefficients depend",
)
for _name in ("ProportionalIntensityHPP", "ProportionalIntensityNHPP"):
    PLANS[_name] = Plan(_pi_own, 42, 60, params=lambda m: np.asarray(m._mle))


def _step_own(case, truth, n):
    # Draws from a step baseline put the events of many items at its few
    # event times, ties a continuous-time partial likelihood is not
    # built for: Efron's handling (the fixture's) biases both the
    # coefficient and the baseline, where Breslow's estimating equation
    # is unbiased for the draws' law, an event with probability
    # dLambda(t | Z) at each baseline time (DECISIONS.md, 29 Nov 2026).
    draw = _pi_own(case, truth, n)
    return lambda rng: {**draw(rng), "tie_method": "breslow"}


PLANS["AndersenGill"] = Plan(
    _step_own,
    42,
    60,
    params=lambda m: np.asarray(m.params),
    note="drawn from the fitted step baseline and refitted with "
    "Breslow's ties (see _step_own)",
)


def _cause_step_own(case, truth, n):
    # The model's own simulation, n / 3 items at each of the fixture's
    # covariate values (as _pi_own), each event with its type; refitted
    # with Breslow's ties for the reason _step_own gives.
    levels = np.unique(case.data()["Z"])

    def draw(rng):
        parts = []
        for k, z in enumerate(levels):
            d = truth.time_terminated_simulation_data(
                T_REC, Z=[z], items=n // len(levels), random_state=rng
            )
            parts.append(
                (
                    d.x,
                    d.i + 1000 * k,
                    d.c,
                    d.n,
                    np.asarray(d.e, dtype=object),
                    np.full(d.x.size, z),
                )
            )
        x, i, c, counts, e, Z = (np.concatenate(p) for p in zip(*parts))
        return {
            "x": x,
            "i": i,
            "c": c,
            "n": counts,
            "e": e,
            "Z": Z[:, None],
            "tie_method": "breslow",
        }

    return draw


PLANS["CauseSpecificAndersenGill"] = Plan(
    _cause_step_own,
    42,
    60,
    params=lambda m: np.concatenate(
        [np.asarray(m.models[e].params) for e in m.event_types]
    ),
    note="each type drawn from its own fitted step baseline (the model's "
    "time_terminated_simulation_data) and refitted with Breslow's ties "
    "(see _step_own)",
)
# Items simulated for a renewal model's MCF (the true one included).
N_MCF = 5000
_AT_BOUND = (
    "the fixture's restoration is on its boundary ({}), where the "
    "estimate has a mass and is biased by design, so only alpha and beta "
    "are held to the bias rule"
)
for _name, _bound in (
    ("GeneralizedRenewal", "q = 0"),
    ("GeneralizedRenewal[kijima ii]", "q = 0"),
    ("ARA", "rho = 1"),
    ("ARI", "rho = 1"),
):
    PLANS[_name] = Plan(
        _recurrent_own,
        40,
        30,
        params=_renewal_params(boundary=True),
        curve=_mcf_curve(N_MCF),
        note=_AT_BOUND.format(_bound),
    )
PLANS["GeneralizedOneRenewal"] = Plan(
    _recurrent_own,
    40,
    20,
    params=_renewal_params(boundary=False),
    curve=_mcf_curve(N_MCF),
)
# The fixture's restoration is on its boundary, as the plain models' is,
# and is left out. The others share some of its bias: over 150 replicates
# of this design beta's standardised bias was 0.37 with q fitted (0.85
# where q was above 0) and 0.16 with q held at the true 0, the small-
# sample bias of a Weibull shape.
for _name in (
    "ProportionalIntensityRenewal",
    "ProportionalIntensityRenewal[kijima ii]",
    "ProportionalIntensityARA",
):
    PLANS[_name] = Plan(
        _pi_own,
        42,
        30,
        params=_renewal_params(boundary=True),
        curve=_mcf_regression_curve(N_MCF),
        note=_AT_BOUND.format("q = 0, rho = 1"),
    )
# Known misses (the maintainer, 26 Dec 2026; DECISIONS.md).
_SHAPE_BIAS = (
    "A small-sample bias with the restoration on its edge: over 900 "
    "replicates of other seeds {}, a shape of 2.18 for 2.13; the draws of "
    "this seed land above it"
)
for _name, _was, _over in (
    ("ProportionalIntensityRenewal", 0.8348, "0.37"),
    ("ProportionalIntensityRenewal[kijima ii]", 0.9075, "0.40"),
):
    PLANS[_name] = replace(
        PLANS[_name],
        recorded={
            f"{_name} standardised bias [1]": (
                _was,
                _SHAPE_BIAS.format(_over),
            )
        },
    )


def _at(params):
    # The fixture's model at chosen parameters.
    return lambda model: model.with_params(params)


# The ARI and G1 regressions are simulated from a repair chosen well inside
# its range, not the fixture's (rho = 1), and are held to it.
for _name, _truth in (
    ("ProportionalIntensityARI", [0.5, 15.0, 2.0, 0.5]),
    ("ProportionalIntensityG1Renewal", [0.1, 15.0, 2.0, 0.5]),
):
    PLANS[_name] = Plan(
        _pi_own,
        42,
        30,
        params=lambda model: np.asarray(model.params, dtype=float),
        curve=_mcf_regression_curve(N_MCF),
        truth=_at(_truth),
        note="simulated from a chosen repair inside its range",
    )
PLANS["NonParametricCounting"] = Plan(
    _superposed,
    40,
    60,
    truth_curve=_interpolated_truth,
    note="drawn from the fixture's MCF interpolated linearly (see "
    "_cause_events); the curve only",
)
PLANS["CauseSpecificMCF"] = Plan(
    _superposed,
    40,
    60,
    truth_curve=_interpolated_truth,
    note=PLANS["NonParametricCounting"].note,
)
PLANS["CauseSpecificNHPP"] = Plan(
    _superposed, 40, 60, params=_cause_nhpp_params
)
PLANS["CauseSpecificProportionalIntensity"] = Plan(
    _superposed_at_levels, 42, 60, params=_cause_pi_params
)

# Degradation: n is the number of units.
_INDUCED_NOTE = (
    "the curve is the induced life (the population's), not the "
    "pseudo-failure-time Weibull, which only summarises it"
)
for _name in ("DegradationAnalysis[linear]", "DegradationAnalysis[power]"):
    PLANS[_name] = Plan(
        _paths,
        40,
        60,
        params=_path_params,
        curve=_induced_curve,
        grid=_quantile_grid,
        note=_INDUCED_NOTE,
    )
PLANS["DegradationAnalysis[spline]"] = Plan(
    _paths,
    40,
    60,
    # every parameter but the bend's between-unit variance (the last)
    params=lambda m: _path_params(m)[:-1],
    curve=_induced_curve,
    grid=_quantile_grid,
    note=_INDUCED_NOTE + "; the bend's between-unit variance is not held "
    "to the bias rule: the fixture's (0.209) is 1.1% of the variance of "
    "one unit's own estimate of the bend (18.5, from its ten readings and "
    "the noise), so at 40 units it is as good as on the boundary, and an "
    "estimate kept to a valid covariance (clipped, or REML) is biased up "
    "(z 0.62 here; the unclipped moment estimate is unbiased, z -0.02 in "
    "600 refits). calibration/test_coverage_degradation.py::"
    "test_spline_bend_variance checks both: unbiased unclipped, and "
    "within the rule once the bend's spread is one the readings can tell",
)
PLANS["InducedFailureDistribution"] = Plan(
    _paths,
    40,
    60,
    grid=_quantile_grid,
    note="its paths are drawn from the DegradationAnalysis[linear] fit it "
    "is induced from; a Monte Carlo distribution: the curve only",
)
PLANS["WienerProcess"] = Plan(
    _process("wiener"),
    30,
    100,
    params=lambda m: np.asarray(m.params),
    grid=_quantile_grid,
)
PLANS["GammaProcess"] = Plan(
    _process("gamma"),
    30,
    100,
    params=lambda m: np.asarray(m.params),
    grid=_quantile_grid,
)
PLANS["DestructiveDegradation"] = Plan(
    _destructive,
    200,
    100,
    params=_destructive_params,
    grid=_quantile_grid,
)

for _name in (
    "IndependenceCopula",
    "ClaytonCopula",
    "GumbelCopula",
    "FrankCopula",
    "GaussianCopula",
    "JoeCopula",
    "ClaytonCopula[rotation=180]",
):
    PLANS[_name] = Plan(
        _copula, 300, 60, params=_copula_params, grid=_copula_grid
    )
for _name in ("CopulaRegression", "CopulaRegression[dependence]"):
    PLANS[_name] = Plan(
        _copula_regression,
        300,
        60,
        params=lambda model: model.params,
        grid=_copula_grid,
    )
_COPULA_EDGE = (
    "the fixture's {} is {}, {}: it is not held to the bias rule (its "
    "estimate piles up at the edge), the other parameters and the margins "
    "are"
)
PLANS["AMHCopula"] = Plan(
    _copula,
    300,
    60,
    params=_copula_params_except("theta"),
    grid=_copula_grid,
    note=_COPULA_EDGE.format(
        "theta",
        "1",
        "the upper end of the family's [-1, 1] (its data are more "
        "dependent than AMH reaches)",
    ),
)
PLANS["StudentTCopula"] = Plan(
    _copula,
    300,
    60,
    params=_copula_params_except("nu"),
    grid=_copula_grid,
    note=_COPULA_EDGE.format("nu", "1.3e14", "the Gaussian limit (nu -> inf)"),
)
for _name in (
    "GaussianCopula[D=3]",
    "GaussianCopula[D=3,exchangeable]",
    "ClaytonCopula[D=3]",
    "GumbelCopula[D=3]",
    "FrankCopula[D=3]",
    "JoeCopula[D=3]",
):
    PLANS[_name] = Plan(
        _copula, 300, 60, params=_copula_params, grid=_copula_grid_nd
    )

# A known miss (the maintainer, 26 Dec 2026; DECISIONS.md)
PLANS["FrankCopula[D=3]"] = replace(
    PLANS["FrankCopula[D=3]"],
    recorded={
        "FrankCopula[D=3] standardised bias [2]": (
            0.5982,
            "The draws of this seed: over 1,200 replicates of another it is "
            "0.10, the small-sample bias of a Weibull shape",
        )
    },
)


def _vine_curve(case, model, grid):
    # A vine has no joint sf or CDF (refused, saying to estimate them from
    # draws): the curve is the conditional CDF of the last series given
    # the others, which it does compute.
    return np.asarray(model.conditional_cdf(grid, of=2), dtype=float)


PLANS["VineCopula[D=3]"] = Plan(
    _copula,
    300,
    60,
    params=_copula_params,
    curve=_vine_curve,
    grid=_copula_grid_nd,
    note="the curve is the conditional CDF of the last series given the "
    "others: a vine has no joint sf or CDF",
)


def _copula_middle_censored(case, truth, n):
    # The second series (the middle of the vine's order, not one of its
    # ends) right censored at its true 75% point, the series the case's
    # fixture censors (the fixture right censors its five longest lives
    # at four fifths of each, ``copula3_censored_data``; the plan draws
    # censoring of a fixed point in place of that): those rows'
    # likelihood is a quadrature.
    limit = float(truth.margins[1].qf(0.75))

    def draw(rng):
        x = np.asarray(truth.random(n, random_state=rng), dtype=float)
        c = np.zeros(x.shape, int)
        c[:, 1] = x[:, 1] > limit
        x[:, 1] = np.minimum(x[:, 1], limit)
        return {"x": x, "c": c}

    return draw


PLANS["VineCopula[D=3,censored]"] = Plan(
    _copula_middle_censored,
    300,
    60,
    params=_copula_params,
    curve=_vine_curve,
    grid=_copula_grid_nd,
    note="the curve is the conditional CDF of the last series given the "
    "others: a vine has no joint sf or CDF",
)
PLANS["StudentTCopula[D=3]"] = Plan(
    _copula,
    300,
    60,
    params=_copula_params_except("nu"),
    grid=_copula_grid_nd,
    note=_COPULA_EDGE.format("nu", "6.5e14", "the Gaussian limit (nu -> inf)"),
)


_NO_DATA = "built from its parameters (or a constant), not fitted to data"
_ML = (
    "beta ML: a tree refitted to data drawn from a tree grows its own "
    "partition, so there is neither a parameter nor a fixed curve to "
    "recover"
)
EXCLUDED: dict[str, str] = {
    "Beta4[interior]": "the same model and fit as 'Beta4', planned there; "
    "this case's data are for the sweeps of the bounds of a fit with a "
    "finite maximum",
    "CauseSpecificNHPP[HPP]": "each cause's fit is the HPP's, planned at "
    "'HPP', and the cause-by-cause structure is planned at "
    "'CauseSpecificNHPP'; this case is for the sweeps of an HPP cause's "
    "exact bounds (#1670)",
    **dict.fromkeys(
        (
            "Exponential[complete]",
            "LogNormal[complete]",
            "Weibull[complete]",
            "Gumbel[complete]",
        ),
        "the same model and fit as the case of the family's name, planned "
        "there; this case's complete data are for the sweeps of its exact "
        "bounds (#1639)",
    ),
    **dict.fromkeys(
        ("WeibullFrailty[entry]", "WeibullFrailty[interval]"),
        "the fixture's frailty variance is 0, on its boundary, where the "
        "plans' draws have no groups, and delayed entry is drawn with the "
        "frailty: univariate/regression/test_frailty_entry_interval.py "
        "simulates groups with a frailty, under each sampling and with "
        "inspections, and checks the recovery of the parameters",
    ),
    **dict.fromkeys(
        ("RelativeSurvival", "ExcessHazard"),
        "the plans draw lifetimes from the model alone, and relative "
        "survival data need each unit's population death time too, drawn "
        "from its rate table: recovery and the bounds' coverage on such "
        "data are checked by calibration/test_coverage_relative_survival.py "
        "and tests/univariate/test_relative_survival.py",
    ),
    **dict.fromkeys(
        (
            "PanelCountMCF",
            "PanelCountRegression",
            "CauseSpecificPanelCountMCF",
            "CauseSpecificPanelCountRegression",
        ),
        "no simulation from the model: the mean function is a step "
        "function with no shape beyond the inspection times and the model "
        "does not say how counts vary about the mean. Recovery from "
        "simulated (mixed Poisson) panel counts is tested in "
        "tests/recurrent/test_panel_count.py and the bounds' coverage in "
        "calibration/test_coverage_panel_count.py (by cause: "
        "test_cause_specific_panel_count.py and "
        "test_coverage_panel_count_causes.py)",
    ),
    "IntervalCoxPH": "its fixture is interval censored, and the "
    "regression plans draw exact and right-censored times, which would "
    "check the grouped-data likelihood rather than the interval one; its "
    "coefficients' coverage on simulated interval-censored data is "
    "calibration/test_coverage_interval_cox.py's",
    "CoxPH[interval]": "its fixture is interval censored and fitted by "
    "the full likelihood (CoxNPMLEModel), and the regression plans draw "
    "exact and right-censored times, which CoxPH fits by its partial "
    "likelihood (planned above as CoxPH): the route would not be checked. "
    "With one cause it is IntervalCoxPH's fit "
    "(tests/univariate/regression/test_cox_npmle.py), whose coverage on "
    "simulated interval-censored data is "
    "calibration/test_coverage_interval_cox.py's",
    "CoxPH[interval, causes]": "its fixture is interval censored with "
    "causes and fitted by the full likelihood (CoxNPMLEModel), and the "
    "competing-risks plans draw exact and right-censored times, which "
    "CoxPH fits by its partial likelihood: the route would not be "
    "checked. Its coefficients' coverage on simulated interval-censored "
    "data with causes and delayed entry is "
    "calibration/test_coverage_cox_npmle.py's",
    "CoxPH[right-truncated]": "its fixture is right truncated with no "
    "estimated coefficient and fitted by the full likelihood "
    "(CoxNPMLEModel), and the regression plans draw untruncated times, "
    "which CoxPH fits by its partial likelihood: the route would not be "
    "checked. Its estimate is the product-limit estimator in reversed "
    "time, checked in closed form and against R survival in "
    "tests/univariate/regression/test_cox_npmle_wald.py",
    "FineGray[strata]": "the competing-risks simulator draws every unit "
    "from one baseline and one censoring distribution; recovery and "
    "coverage of the stratified fit are checked by its own study "
    "(test_coverage_regression.py, three strata with their own baselines "
    "and censoring)",
    "FineGray[cluster]": "the estimate is the plain FineGray fit's, planned "
    "above; what the clusters change, the standard errors, is checked by "
    "its own study with dependent units (test_coverage_regression.py)",
    "FineGray[tl]": "the competing-risks simulator (_cr) draws no entry "
    "times, so a refit would not use the delayed entry the case is for; "
    "recovery and coverage of the fit with delayed entry (its "
    "coefficients and its Wald and bootstrap incidence bounds) are "
    "checked by its own study (test_coverage_fine_gray_entry.py)",
    **dict.fromkeys(
        ("PrenticeWilliamsPeterson", "PrenticeWilliamsPeterson[gap]"),
        "the fixture's baselines per event number are each estimated "
        "from at most three items, so their steps exceed 1 at its "
        "covariates (an event certain, the expected count short of the "
        "model's): the draws are not of the fitted model. Simulation and "
        "refit are checked on a baseline from 300 items in "
        "tests/recurrent/test_recurrent_cox_robust.py",
    ),
    "WeiLinWeissfeld": "no simulation from the model: it specifies the "
    "time to each event number only marginally, not how an item's events "
    "follow one another, so it has no history to draw (it refuses, naming "
    "the conditional models). Recovery from simulated processes is tested "
    "in tests/recurrent/test_recurrent_cox.py",
    **dict.fromkeys(
        (
            "MultiState",
            "MultiStateProportionalHazards",
            "MultiStateProportionalHazards[shared]",
            "MultiStateProportionalHazards[reset]",
        ),
        "no simulation from the model: its fit is a step estimate of the "
        "transition hazards with no shape beyond the data, and the models "
        "have no random() to draw a unit's path through the states. "
        "Recovery of Markov models simulated with known constant hazards "
        "(the Aalen-Johansen estimate, and the Cox model's coefficients "
        "and predicted probabilities, against the matrix exponential) is "
        "tested in tests/multistate/test_multistate.py",
    ),
    "LandmarkCox": "no simulation from the model: a dynamic prediction "
    "from a landmark, with a step baseline per landmark and no random(); "
    "its own study, calibration/test_coverage_landmark.py, simulates "
    "lifetimes from a proportional-hazards truth and checks the coverage "
    "of the robust intervals on the coefficients and a window "
    "probability",
    "Weibull[bayes]": "a posterior, whose calibration is the "
    "simulation-based calibration study (calibration/test_sbc_bayes.py)",
    "Exponential[bayes]": "a posterior, whose calibration is the "
    "simulation-based calibration study (calibration/test_sbc_bayes.py)",
    **dict.fromkeys(
        ("CrowAMSAA[bayes]", "HPP[bayes]", "ProportionalIntensityHPP[bayes]"),
        "a posterior, whose calibration is the simulation-based "
        "calibration study (calibration/test_sbc_recurrent_bayes.py)",
    ),
    **dict.fromkeys(
        (
            "GeneralizedRenewal[bayes]",
            "GeneralizedOneRenewal[bayes]",
            "ARA[bayes]",
            "ARI[bayes]",
        ),
        "a posterior, not a point estimate to recover: its calibration, "
        "with truths piled against perfect repair, is the simulation-based "
        "calibration study (calibration/test_sbc_renewal_bayes.py)",
    ),
    "CauseSpecificNHPP[bayes]": "a posterior, not a point estimate to "
    "recover: each cause's process is fitted by its own fit_bayes, "
    "checked in tests/bayes/test_recurrent_bayes_more.py (no "
    "simulation-based calibration study of the joint posterior yet)",
    **dict.fromkeys(
        (
            "ParametricCompetingRisks[bayes]",
            "ParametricCompetingRisks[interval, bayes]",
            "ParametricCompetingRisksRegression[bayes]",
        ),
        "a posterior, not a point estimate to recover: each cause is "
        "its distribution's (or regression's) own fit_bayes. The "
        "calibration of the incidence's credible intervals is "
        "calibration/test_sbc_competing_risks_bayes.py (exact times, "
        "no regression); recovery with inspection windows is "
        "tests/bayes/test_competing_risks_bayes_windows.py",
    ),
    **dict.fromkeys(
        (
            "ParametricMultiState[bayes]",
            "ParametricMultiStateRegression[bayes]",
        ),
        "a posterior, not a point estimate to recover, and a history of "
        "moves between states, which a model draw does not give (no "
        "simulator of paths): each transition is its own fit_bayes, "
        "checked in tests/bayes/test_multistate_bayes.py and "
        "tests/bayes/test_regression_cr_ms_bayes.py",
    ),
    "CoxPH[bayes]": "a posterior, not a point estimate to recover: its "
    "calibration is the simulation-based calibration study "
    "(calibration/test_sbc_cox_bayes.py), and the same model in PyMC is "
    "compared in calibration/test_cox_bayes_pymc.py",
    "WeibullMixtureCure[bayes]": "a posterior, not a point estimate to "
    "recover: the coverage of its credible intervals on simulated data is "
    "the calibration study calibration/test_coverage_mixture_cure_bayes.py",
    **dict.fromkeys(
        ("WeibullPH[bayes]", "WeibullPO[bayes]", "ExponentialAH[bayes]"),
        "a posterior, not a point estimate to recover: "
        "the Laplace engine checks its normal against the exact posterior "
        "(tests/bayes/test_laplace.py), the fit is tested in "
        "tests/bayes/test_fit_regression.py and the coverage of its "
        "credible intervals is the calibration study "
        "calibration/test_coverage_laplace_regression.py",
    ),
    **{
        case: "a posterior, not a point estimate to recover: the fit is "
        "compared with the grid engine's exact posterior on small data in "
        f"tests/bayes/{where} and the coverage of its credible intervals "
        "is the calibration study "
        "calibration/test_coverage_laplace_families.py"
        for case, where in (
            (
                "WeibullDistributional[bayes]",
                "test_distributional_bayes.py::"
                "test_small_data_against_the_grid",
            ),
            (
                "WeibullZeroInflated[bayes]",
                "test_distributional_bayes.py::"
                "test_small_data_against_the_grid",
            ),
            (
                "WeibullPromotionTimeCure[bayes]",
                "test_distributional_bayes.py::"
                "test_small_data_against_the_grid",
            ),
            (
                "RoystonParmar[bayes]",
                "test_royston_parmar_bayes.py::"
                "test_small_data_against_the_grid",
            ),
            (
                "RoystonParmarPH[bayes]",
                "test_royston_parmar_bayes.py::"
                "test_a_small_regression_against_the_grid",
            ),
            (
                "WeibullFrailty[bayes]",
                "test_frailty_bayes.py::test_small_data_against_the_grid",
            ),
        )
    },
    **dict.fromkeys(
        (
            "ParametricPanelMultiState[bayes]",
            "ParametricPanelMultiStateRegression[bayes]",
        ),
        "a posterior, not a point estimate to recover, of states seen only "
        "at visits: its calibration is the simulation-based calibration "
        "study (calibration/test_sbc_region_bayes.py)",
    ),
    **dict.fromkeys(
        ("JelinskiMoranda[bayes]", "LittlewoodVerrall[bayes]"),
        "a posterior, not a point estimate to recover: its calibration is "
        "the simulation-based calibration study "
        "(calibration/test_sbc_region_bayes.py)",
    ),
    "DegradationAnalysis[bayes]": "a posterior, not a point estimate to "
    "recover: its calibration, and the coverage of its predictions, are "
    "calibration/test_coverage_degradation_bayes.py's",
    "ParametricMultiState[truncated]": "a history of moves between "
    "states kept only where the unit reached a state by its cut-off, "
    "which a model draw does not give (no simulator of paths): recovery "
    "under simulated truncation, and the bias of ignoring it, is in "
    "tests/multistate/test_parametric_truncation.py",
    **dict.fromkeys(
        (
            "ParametricMultiState[interval]",
            "ParametricMultiStateRegression[interval]",
        ),
        "a history of moves between states, with the move into a state "
        "known only to lie between two visits, which a model draw does not "
        "give (no simulator of paths): recovery of the Weibull hazards from "
        "simulated interval-censored paths is in "
        "tests/multistate/test_interval.py, and of the parameters' bias and "
        "bounds' coverage in calibration/test_coverage_multistate_interval.py",
    ),
    "ParametricPanelMultiState": "states seen only at visits, a history "
    "which a model draw does not give (no simulator of visit schedules or "
    "paths): its own study, "
    "calibration/test_coverage_multistate_panel_parametric.py, simulates "
    "panels and checks the parameters' bias and the bounds' coverage",
    "ParametricPanelMultiStateRegression": "states seen only at visits, a "
    "history which a model draw does not give (no simulator of visit "
    "schedules or paths): its own study, "
    "calibration/test_coverage_multistate_panel_regression.py, simulates "
    "panels and checks the coefficients' bias and the bounds' coverage",
    **dict.fromkeys(
        ("Dabrowska", "Dabrowska[prentice-cai]", "Dabrowska[lin-ying]"),
        "no simulation from the model: the estimate is a step surface "
        "over the observed pairs and has no random(). Its own study, "
        "calibration/test_coverage_dabrowska.py, draws pairs from a copula "
        "with known margins and checks the coverage of the bounds on the "
        "joint survival against the copula's closed form",
    ),
    "BivariateTurnbull": "no simulation from the model: the estimate is "
    "masses on rectangles, with no place in them, and has no random(). "
    "multivariate/test_bivariate_turnbull.py draws inspected pairs from a "
    "copula and checks the estimate against the copula's joint survival",
    "WeibullJointPH[markers]": "a lifetime with readings of two markers "
    "along it, which a model draw does not give: recovery of fleets "
    "simulated with two markers is in "
    "univariate/joint/test_joint_markers.py",
    **dict.fromkeys(
        ("QuantileRegression", "QuantileRegression[portnoy]"),
        "the quantile process fitted to the fixture's 30 rows is constant "
        "over runs of levels, so each row's distribution is a step function "
        "with jumps of up to 0.17: data drawn from it are tied at those "
        "steps, a refit's steps fall beside the truth's, and the curve check, "
        "read at the data's own times, sees a whole jump (0.09 at worst over "
        "40 refits of 300, with the step-function plan BuckleyJames then "
        "had). Recovery of the coefficient process from continuous data "
        "with known quantiles is tested in "
        "tests/univariate/regression/test_quantile_regression.py",
    ),
    "NeverOccurs": _NO_DATA,
    "InstantlyOccurs": _NO_DATA,
    "SurvivalTree[weibull]": _ML,
    "SurvivalTree[exponential]": _ML,
    "SurvivalTree[non-parametric]": _ML,
    "RandomSurvivalForest": _ML,
    "SurvivalTree[causes, weibull]": _ML,
    "SurvivalTree[causes, non-parametric]": _ML,
    "RandomSurvivalForest[causes]": _ML,
    "AdditiveHazards": "documented: the Lin-Ying cumulative hazard need "
    "not be monotone, and the fixture's sf exceeds 1 (1.054 at t = 1 at "
    "the row (0, -0.8)) even where beta'Z >= 0: not a distribution to "
    "draw from",
    "CoxAalen": "as for AalenAdditive: the fixture's fit (30 rows, 20 "
    "event times) has an additive part that falls at up to 6 of its steps "
    "for a row, so the curve drawn from (its running maximum) is not a "
    "Cox-Aalen model in Z: its own study, "
    "calibration/test_coverage_cox_aalen.py, simulates from a true "
    "Cox-Aalen model",
    "AalenAdditive": "the fixture's fit (30 rows, 20 event times) has a "
    "cumulative hazard that falls at 3 to 8 of its steps for every row, so "
    "the curve drawn from (its running maximum) is not an additive model "
    "in Z and refits of it are biased (0.061 at worst over 40 refits of "
    "300): its own study, calibration/test_coverage_aalen.py, simulates "
    "from a true additive model",
    **dict.fromkeys(
        ("ParametricMultiState", "ParametricMultiStateRegression"),
        "a history of moves between states, which a model draw does not "
        "give (no simulator of paths): recovery of each transition's "
        "parameters and of the occupation probabilities from simulated "
        "Markov paths is tested in tests/multistate/test_parametric.py",
    ),
    **dict.fromkeys(
        (
            "ParametricMultiState[reset]",
            "ParametricMultiStateRegression[reset]",
        ),
        "a history of moves between states, which a model draw does not "
        "give (no simulator of paths): recovery of each transition's "
        "parameters from simulated semi-Markov paths is tested in "
        "tests/multistate/test_semimarkov.py, and the coverage of the "
        "occupancy and length-of-stay bounds in "
        "calibration/test_coverage_semimarkov.py",
    ),
    **dict.fromkeys(
        ("PanelMultiState", "PanelMultiStateRegression"),
        "states seen only at visits, a history which a model draw does not "
        "give (no simulator of visit schedules or paths): recovery of the "
        "intensities and the coverage of their bounds from simulated "
        "panels is calibration/test_coverage_multistate_panel.py, and the "
        "models' special cases are in tests/multistate/test_panel.py",
    ),
    **dict.fromkeys(
        (
            "PanelMultiState[misclassification]",
            "PanelMultiStateRegression[misclassification]",
            "PanelMultiStateRegression[misclassification_covariates]",
        ),
        "misread states seen only at visits, a history which a model draw "
        "does not give (no simulator of visit schedules, paths or "
        "readings): recovery of the intensities and the probabilities "
        "from simulated panels is tested in "
        "tests/multistate/test_panel_misclassification.py and "
        "test_panel_misclassification_covariates.py and "
        "test_panel_initial_covariates.py, and the "
        "coverage of their bounds in "
        "calibration/test_coverage_multistate_panel_misclassification.py",
    ),
    **dict.fromkeys(
        (
            "CrowAMSAA[frailty=gamma]",
            "CoxLewis[frailty=gamma]",
            "Duane[frailty=lognormal]",
            "ProportionalIntensityNHPP[frailty=gamma]",
            "ProportionalIntensityNHPP[frailty=lognormal]",
        ),
        "a fleet whose units each have a frailty, which a model draw does "
        "not give (the model has no simulator): its own study, "
        "calibration/test_coverage_shared_frailty.py, simulates fleets "
        "from the definition and checks the parameters' bias and "
        "coverage, the bands, the forecast interval and the size of the "
        "test of no frailty; recovery with covariates is in "
        "recurrent/test_shared_frailty.py",
    ),
    "CrowAMSAA[frailty=gamma,nested]": "a fleet whose clusters and items "
    "each have a frailty, which a model draw does not give (the model has "
    "no simulator): its own study, "
    "calibration/test_coverage_nested_frailty.py, simulates fleets from "
    "the definition and checks the parameters' bias and coverage, the "
    "bands, the forecast interval and the size of the tests of no frailty",
    "ProportionalIntensityNHPP[frailty=gamma,nested]": "a fleet whose "
    "clusters and items each have a frailty, which a model draw does not "
    "give (the model has no simulator): recurrent/test_nested_frailty.py "
    "simulates fleets from the definition and checks the recovery of every "
    "parameter, the coefficient among them; the coverage of the bounds is "
    "studied without covariates, in "
    "calibration/test_coverage_nested_frailty.py",
    **dict.fromkeys(
        ("CompetingRisksFrailty", "CompetingRisksFrailty[entry]"),
        "groups which each have a frailty, which a model draw does not give "
        "(the model has no simulator): univariate/competing_risks/"
        "test_competing_risks_frailty.py simulates groups from the "
        "definition, delayed entry among them, and checks the recovery of "
        "every parameter",
    ),
    "CauseSpecificFrailty": "items which each have a frailty, which a model "
    "draw does not give (the model has no simulator): its own study, "
    "calibration/test_coverage_cause_frailty.py, simulates items from the "
    "definition and checks the parameters' bias, the bounds' coverage and "
    "the size of the test of no frailty",
    **dict.fromkeys(
        ("RecurrentCoxFrailty", "RecurrentCoxFrailty[lognormal]"),
        "items which each have a frailty, which a model draw does not give "
        "(the model has no simulator): recurrent/test_recurrent_cox_frailty"
        ".py simulates items from the definition, late entry among them, "
        "and checks the recovery of the parameters and the baseline and "
        "the size of the test of no frailty",
    ),
    "CrowAMSAA[frailty=inverse_gaussian]": "a fleet whose units each have "
    "a frailty, which a model draw does not give (the model has no "
    "simulator): calibration/test_coverage_laplace_frailty.py simulates "
    "fleets with inverse Gaussian and positive stable frailties from the "
    "definition and checks the parameters' recovery and coverage",
    "TerminalMCF": "recurrent events and a terminal event per unit, which "
    "a non-parametric mean cannot draw: recurrent/test_terminal_mcf.py "
    "simulates units with a known mean and checks the bias, the variance "
    "and the coverage of the bounds",
    "GhoshLin": "recurrent events and a terminal event per unit, which a "
    "semi-parametric mean cannot draw: its own study, "
    "calibration/test_coverage_ghosh_lin.py, simulates units for which "
    "the proportional means model holds and checks the coverage of the "
    "coefficients and of the mean",
    "JointFrailty": "recurrent events and a terminal event per unit, "
    "which a model draw of one function does not give: its own study, "
    "calibration/test_coverage_joint_frailty.py, simulates units with "
    "random() and checks the parameters' bias and coverage, the bands and "
    "the size of the test of no frailty",
    "WeibullJointPH": "a lifetime with marker readings along it, which a "
    "model draw does not give: its own study, "
    "calibration/test_coverage_joint.py, simulates fleets with markers and "
    "checks the parameters' bias and coverage and the dynamic-prediction "
    "bands",
    **{
        f"WeibullJointPH[{_link}]": "a lifetime with marker readings along "
        "it, which a model draw does not give: recovery of fleets simulated "
        "from this link is in univariate/joint/test_joint_links.py"
        for _link in ("slope", "cumulative", "value+slope")
    },
    "WeibullJointPH[lag]": "a lifetime with marker readings along it, "
    "which a model draw does not give: recovery of a fleet simulated with "
    "a lag is in univariate/joint/test_joint_lag.py",
    "WeibullJointPH[weight]": "a lifetime with marker readings along it, "
    "which a model draw does not give: recovery of fleets simulated with "
    "a weight on the accumulated exposure is in "
    "univariate/joint/test_joint_weight.py and "
    "calibration/test_coverage_joint_weight.py",
    "WeibullJointPH[spline]": "a lifetime with marker readings along it, "
    "which a model draw does not give: recovery of fleets simulated on a "
    "spline path is in univariate/joint/test_joint_spline.py and the "
    "study scripts/studies/joint_recovery/knee_study.py",
    "WeibullJointAFT": "a lifetime with marker readings along it, which a "
    "model draw does not give: recovery of fleets simulated from the "
    "accelerated model is in univariate/joint/test_joint_aft.py, and the "
    "recovery study per path model in scripts/studies/joint_recovery",
    "WeibullJointPH[diagonal]": "a lifetime with marker readings along it, "
    "which a model draw does not give: recovery of a fleet simulated with "
    "the line's start and rate uncorrelated is in "
    "univariate/joint/test_joint_random_effects.py",
    "WeibullJointPH[markers+causes]": "lifetimes with two markers' "
    "readings along them and a failure mode, which a model draw does not "
    "give: recovery of a fleet simulated with two markers and two modes "
    "is in univariate/joint/test_joint_marker_causes.py, and the "
    "parameters' bias and coverage in "
    "calibration/test_coverage_joint_marker_causes.py",
    "WeibullJointPH[causes]": "a lifetime with marker readings along it "
    "and a failure mode, which a model draw does not give: recovery of a "
    "fleet simulated with two modes is in "
    "univariate/joint/test_joint_causes.py, and the parameters' bias and "
    "coverage in calibration/test_coverage_joint_causes.py",
    "WeibullJointAFT[causes]": "a lifetime with marker readings along it "
    "and a failure mode, which a model draw does not give: recovery of "
    "fleets simulated with two modes, each ageing at a rate of its own, is "
    "in univariate/joint/test_joint_aft_causes.py",
    "JelinskiMoranda": "one test campaign a fit, with no simulator on the "
    "model, and a campaign that shows no growth has no finite estimate of "
    "N (the fit refuses it), which the plans count as a failed refit: "
    "recovery from 600 simulated campaigns (the coverage of N's bounds and "
    "the median estimate, refusals counted) is "
    "recurrent/test_jelinski_moranda.py's",
    "LittlewoodVerrall": "one test campaign a fit, and gaps no more "
    "scattered than exponential times have no estimate of alpha (the fit "
    "refuses them), which the plans count as a failed refit: recovery "
    "from campaigns simulated by the model's random() is "
    "recurrent/test_littlewood_verrall.py's",
    "ClaytonCopula[margins=KaplanMeier]": "its margins are Kaplan-Meier "
    "steps on the fixture's rows, so data drawn from it are tied at those "
    "steps, and its rank-based covariance refuses ties; the margins have "
    "no parameters to recover. The rank-based estimate's "
    "coverage on continuous data, and the case bootstrap's on censored "
    "data with Kaplan-Meier margins, are "
    "calibration/test_coverage_copula.py's",
}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_every_case_is_planned():
    names = set(CASE_BY_NAME)
    assert not set(PLANS) & set(EXCLUDED), set(PLANS) & set(EXCLUDED)
    assert set(PLANS) | set(EXCLUDED) == names, {
        "neither planned nor excluded": sorted(
            names - set(PLANS) - set(EXCLUDED)
        ),
        "not registered": sorted((set(PLANS) | set(EXCLUDED)) - names),
    }


def _cases():
    out = []
    for key in sorted(PLANS):
        plan = PLANS[key]
        marks = []
        if plan.xfail:
            marks.append(pytest.mark.xfail(strict=True, reason=plan.xfail))
        out.append(pytest.param(key, id=key, marks=marks))
    return out


@pytest.mark.parametrize("name", _cases())
def test_refit(name):
    case, plan = CASE_BY_NAME[name], PLANS[name]
    plan = replace(plan, reps=smoke_reps(plan.reps))
    truth = reg.fitted(case)
    if plan.truth is not None:
        truth = plan.truth(truth)
    seed = zlib.crc32(name.encode())
    state = np.random.get_state()
    # The package's samplers draw from the global stream; seed it too.
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    curve = plan.curve or default_curve
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            draw = plan.simulate(case, truth, plan.n)
            data = draw(rng)
            grid = (plan.grid or default_grid)(case, truth, data)
            true_curve = (plan.truth_curve or curve)(case, truth, grid)
            estimates, curves, failures = [], [], []
            for r in range(plan.reps):
                if r:
                    data = draw(rng)
                try:
                    model = (
                        plan.fit(truth, data) if plan.fit else case.fit(data)
                    )
                except Exception as error:  # a refit that fails is a finding
                    failures.append(repr(error))
                    continue
                if plan.params is not None:
                    estimates.append(plan.params(model))
                curves.append(curve(case, model, grid))
    finally:
        np.random.set_state(state)
    if plan.note:
        print(name + ": " + plan.note)
    print(
        "{}: {} refits of n = {}; {} failed".format(
            name, plan.reps, plan.n, len(failures)
        )
    )
    if smoke_run():
        label = name + " refits failed"
        check_rate(len(failures), plan.reps, 0.01, label, 0.0, "upper")
    else:
        assert len(failures) <= plan.reps // 100, failures[:3]
    # (a recorded miss ends the test, so the curve is checked before it)
    if plan.recorded:
        check_curve(np.array(curves), true_curve, name, plan.curve_slack)
    if plan.params is not None:
        check_params(
            np.array(estimates),
            plan.params(truth),
            name,
            plan.slack,
            plan.recorded,
        )
    if not plan.recorded:
        check_curve(np.array(curves), true_curve, name, plan.curve_slack)


@pytest.mark.parametrize("name", [f"{base}AH" for base in _REAL_LINE])
def test_additive_hazards_random_below_zero(name):
    """``random`` of an additive-hazards model agrees with its own ``ff``
    at 0, as the proportional-hazards sampler does (NormalPH: 0.0109 of
    the draws below 0 against ff(0) = 0.0116). #441: on a baseline over
    the whole real line it drew none below 0 (GumbelAH fixture: ff(0) =
    0.036 at Z = (0, -0.8)), returning 2.7e-20, the floor of its
    bisection, for those draws; refitted as failures at ~0 they biased
    GumbelAH's sigma by -4.5 sd (n = 300, 40 refits)."""
    case = CASE_BY_NAME[name]
    model = reg.fitted(case)
    # (0, -0.8) of the regression fixture, in the additive cases' own
    # covariates (ah_data: 1 - z1, #828)
    row = np.array([0.0, 1.8])
    state = np.random.get_state()
    np.random.seed(397)
    try:
        t = np.asarray(model.random(20000, row[None, :])[0])
    finally:
        np.random.set_state(state)
    below = float(np.mean(t < 0))
    ff0 = float(np.ravel(model.ff(np.array([0.0]), row))[0])
    tol = Z_TOL * math.sqrt(ff0 * (1 - ff0) / t.size) + 0.002
    print(
        "{}: {:.4f} of the draws below 0; ff(0) = {:.4f}".format(
            name, below, ff0
        )
    )
    assert abs(below - ff0) <= tol
