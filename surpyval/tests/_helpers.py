"""Data makers and small helpers shared by several test modules.

A helper that a second test module needs moves here (with a public name)
rather than being copied; see "Where a test goes" in docs/Contributing.rst.
"""

import contextlib
import json
import os
import re
import warnings

import numpy as np
import pytest
from autograd.tracer import isbox
from scipy.stats import kstwo

import surpyval as sp
from surpyval import AcceleratedLife, Exponential, Turnbull, Weibull
from surpyval.datasets import load_rossi_static
from surpyval.life_models import Power

# ---------------------------------------------------------------------------
# A law of the user's own
# ---------------------------------------------------------------------------


def a_law_of_ones_own(family, name="Mine"):
    """A distribution that a user makes from ``family``, one of SurPyval's:
    its cumulative hazard is written anew, so the package must not take it
    for its own. The numbers are those of ``family``, so a test can compare
    the two. (A class that changes nothing is still SurPyval's law.)"""
    kind = type(family)

    class Mine(kind):
        __module__ = "mine"

        def Hf(self, x, *params):
            return 1.0 * kind.Hf(self, x, *params)

    with warnings.catch_warnings():
        # (one of our names on a law of the user's own is warned of)
        warnings.simplefilter("ignore")
        return Mine(name)


# ---------------------------------------------------------------------------
# Calls
# ---------------------------------------------------------------------------


#: NumPy 2.6 deprecates ``isfortran``, which SciPy 1.18 calls in its matrix
#: norm, and so in each step of a ``trust-exact`` search: SciPy's own, which
#: no fit can help. A test that counts warnings, or makes errors of them,
#: leaves this one out, and no other.
SCIPYS_ISFORTRAN = r"numpy\.isfortran is deprecated"


def but_scipys_own(record):
    """The recorded warnings without SciPy's ``SCIPYS_ISFORTRAN``."""
    return [
        w
        for w in record
        if not (
            issubclass(w.category, DeprecationWarning)
            and re.match(SCIPYS_ISFORTRAN, str(w.message))
            and w.filename.endswith(os.path.join("linalg", "_misc.py"))
        )
    ]


@contextlib.contextmanager
def warnings_are_errors():
    """A block that fails on any warning but SciPy's
    ``SCIPYS_ISFORTRAN``."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings(
            "ignore",
            message=SCIPYS_ISFORTRAN,
            category=DeprecationWarning,
            module=r"scipy\.linalg\._misc$",
        )
        yield


def no_warnings(func, *args, **kwargs):
    """``func(*args, **kwargs)``, failing on any warning it gives."""
    with warnings_are_errors():
        return func(*args, **kwargs)


def quietly(fit, *args, **kwargs):
    """``fit(*args, **kwargs)`` with every warning silenced."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit(*args, **kwargs)


#: Of the warning that a likelihood-ratio bound is asked for past the levels
#: SurPyval's are tested to (99%). A test of the search at such a level
#: leaves this one warning out, and no other.
PAST_TESTED = "SurPyval's likelihood-ratio bounds are tested up to"


def dropped_row_messages(record):
    """The "Dropped ..." messages among the recorded warnings."""
    return [str(w.message) for w in record if "Dropped" in str(w.message)]


def json_round_trip(d):
    """JSON round-trip a dict (proves it is JSON-serialisable)."""
    return json.loads(json.dumps(d))


def strict_json_model_round_trip(model):
    """``model`` through strict JSON (no NaN or Infinity literals)."""
    text = json.dumps(model.to_dict(), allow_nan=False)
    return sp.from_dict(json.loads(text))


def fresh_conformance_fit(name):
    """A fresh fit of a conformance fixture, not the shared cached one."""
    from surpyval.tests.conformance.registry import CASE_BY_NAME

    case = CASE_BY_NAME[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return case.fit(case.data())


def lift_weibull_ah_lr_gap(monkeypatch):
    """Let a WeibullAH fit (or another additive hazards fit) run the
    likelihood-ratio searches it is not given: those from the estimate.

    A WeibullAH's bounds are found in its region's slices
    (``additive_hazards/_shape_region``), and most other baselines refuse
    ``method='lr'`` as a documented gap, as their search can stop short. The
    tests that use the fixture to check the shared search engine itself (the
    support constraint, a walk off the doubles' range, the band's own points)
    still run the engine on it: this lets them, for one test, and says nothing
    about the bound a user is offered."""
    from surpyval.univariate.regression._likelihood_ratio import (
        RegressionLikelihoodRatio,
    )
    from surpyval.univariate.regression.parametric_regression_model import (
        ParametricRegressionModel,
    )

    monkeypatch.setattr(
        ParametricRegressionModel, "_lr_gap", lambda self, name=None: None
    )
    search_from_the_estimate(monkeypatch)
    monkeypatch.setattr(
        RegressionLikelihoodRatio, "_linear_alone", lambda self: False
    )


def search_from_the_estimate(monkeypatch):
    """Let an ExponentialAH fit's likelihood-ratio bounds be searched for from
    the estimate, as those of a fit whose likelihood is not concave are, and
    not read from its convex region (``additive_hazards/_linear_region``):
    for the tests that use its fixture to check those searches."""
    from surpyval.univariate.regression._likelihood_ratio import (
        RegressionLikelihoodRatio,
    )

    monkeypatch.setattr(
        RegressionLikelihoodRatio, "_linear", lambda self: None
    )


def finite_difference_covariance(model, rel_step=1e-3):
    """A parametric regression model's covariance and an independent one.

    Returns ``(covariance, reference)`` over the free parameters: the
    model's own, and the inverse of a central-difference Hessian of its
    negative log-likelihood at the same point (that of
    ``_inference_state``), each step ``rel_step`` of the parameter (at
    least 1e-2 of it) and extrapolated (Richardson) from that step and
    half of it."""
    from surpyval.univariate.regression._fit_skeleton import centred_copy

    p_hat, center, cov = model._inference_state()
    p_hat = np.asarray(p_hat, dtype=float)
    free = [
        i
        for i, n in enumerate(model.parameter_names)
        if n not in model._held()
    ]
    data = model.data
    if center is not None and np.any(center):
        data = centred_copy(data, center)

    def f(v):
        full = p_hat.copy()
        full[free] = v
        return float(model.model.neg_ll(data, *full))

    h = rel_step * np.maximum(np.abs(p_hat[free]), 1e-2)
    with np.errstate(all="ignore"):
        H = richardson_hessian(f, p_hat[free], h)
    return cov[np.ix_(free, free)], np.linalg.inv(H)


def richardson_gradient(f, x, step):
    """The gradient of the scalar ``f`` at ``x`` by central differences
    with steps ``step`` (one per coordinate) and half of them,
    extrapolated (Richardson): error O(step**4) from truncation, plus
    about ``eps |f| / step`` from rounding."""
    x = np.asarray(x, dtype=float)
    step = np.broadcast_to(np.asarray(step, dtype=float), x.shape)

    def central(h):
        g = np.empty(x.size)
        for i in range(x.size):
            e = np.zeros(x.size)
            e[i] = h[i]
            g[i] = (float(f(x + e)) - float(f(x - e))) / (2 * h[i])
        return g

    return (4 * central(step / 2) - central(step)) / 3


def richardson_hessian(f, x, step):
    """The Hessian of the scalar ``f`` at ``x`` by central second
    differences with steps ``step`` and half of them, symmetrised and
    extrapolated (Richardson): error O(step**4) from truncation, plus
    about ``eps |f| / step**2`` from rounding."""
    x = np.asarray(x, dtype=float)
    step = np.broadcast_to(np.asarray(step, dtype=float), x.shape)
    k = x.size

    def central(h):
        H = np.empty((k, k))
        for i in range(k):
            for j in range(k):
                ei, ej = np.zeros(k), np.zeros(k)
                ei[i], ej[j] = h[i], h[j]
                H[i, j] = (
                    float(f(x + ei + ej))
                    - float(f(x + ei - ej))
                    - float(f(x - ei + ej))
                    + float(f(x - ei - ej))
                ) / (4 * h[i] * h[j])
        return 0.5 * (H + H.T)

    return (4 * central(step / 2) - central(step)) / 3


def richardson_jacobian(f, x, step):
    """The Jacobian ``d f_i / d x_j`` of the vector ``f`` at ``x``, as
    :func:`richardson_gradient` takes a gradient."""
    x = np.asarray(x, dtype=float)
    step = np.broadcast_to(np.asarray(step, dtype=float), x.shape)

    def central(h):
        cols = []
        for j in range(x.size):
            e = np.zeros(x.size)
            e[j] = h[j]
            up = np.asarray(f(x + e), dtype=float)
            down = np.asarray(f(x - e), dtype=float)
            cols.append((up - down) / (2 * h[j]))
        return np.stack(cols, axis=-1)

    return (4 * central(step / 2) - central(step)) / 3


def neg_ll_at(model, theta):
    """A univariate model's negative log-likelihood at ``theta``."""
    with np.errstate(all="ignore"):
        return float(
            model.dist._neg_ll_func(
                model.surv_data, *theta, model.gamma, model.f0, model.lfp_p
            )
        )


def tree_leaves(node):
    """The terminal nodes under ``node`` of a survival tree."""
    from surpyval.ml.forest.node import TerminalNode

    if isinstance(node, TerminalNode):
        return [node]
    return tree_leaves(node.left_child) + tree_leaves(node.right_child)


# ---------------------------------------------------------------------------
# Univariate data
# ---------------------------------------------------------------------------


def sharp_drop_long_tail_data():
    """A sharp drop followed by a long flat tail, which makes an ordinary
    cubic spline through the Kaplan-Meier estimate overshoot below zero."""
    return np.array([1.0, 2.0, 3.0, 3.2, 3.4, 8.0, 12.0, 20.0])


def small_kaplan_meier():
    """A Kaplan-Meier fit to five values, two of them censored."""
    return sp.KaplanMeier.fit([1, 2, 3, 4, 5], c=[0, 1, 0, 0, 1])


# The 11-row mixed-censoring example from the docs review.
TURNBULL_MIXED_CENSORING = dict(
    x=[1, 2, [3, 6], 7, 8, 9, [5, 9], [4, 10], [7, 10], 11, 12],
    c=[1, 1, 2, 0, 0, 0, 2, 2, 2, -1, 0],
    n=[1, 2, 1, 3, 2, 2, 1, 1, 2, 1, 1],
)


def fit_turnbull_quietly(**kwargs):
    """``Turnbull.fit`` without its convergence warnings."""
    with warnings.catch_warnings():
        # Some of these fits are deliberately slow to converge; the
        # warning is not what is under test.
        warnings.simplefilter("ignore", UserWarning)
        return Turnbull.fit(**kwargs)


def random_right_censoring(t, rng, c_max):
    """``t`` censored by uniform times on ``(0, c_max)``: ``(x, c)``."""
    cens = rng.uniform(0, c_max, t.size)
    return np.minimum(t, cens), (cens < t).astype(int)


# ---------------------------------------------------------------------------
# Regression and competing-risks data
# ---------------------------------------------------------------------------


def weibull_ph_data(n: int = 200, seed: int = 0) -> tuple:
    """Weibull proportional-hazards times on one normal covariate."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, 1))
    x = 10 * rng.weibull(1.5, n) * np.exp(-0.5 * Z[:, 0] / 1.5)
    return x, Z


def weibull_binary_covariate_data(n=100, seed=1, effect=-0.5):
    """Weibull times scaled by a binary covariate (global seed)."""
    np.random.seed(seed)
    Z = np.random.binomial(1, 0.5, n).reshape(-1, 1)
    x = Weibull.random(n, 10, 2) * np.exp(effect * Z[:, 0])
    return x, Z


def counted_regression_data() -> tuple:
    """Rounded exponential times with counts: ``(x, Z, n, c)``."""
    rng = np.random.default_rng(7)
    x = np.round(rng.exponential(5, 50)) + 1
    Z = rng.normal(size=(50, 1))
    n = rng.integers(1, 4, 50)
    c = (rng.uniform(size=50) < 0.2).astype(int)
    return x, Z, n, c


def fitted_accelerated_life_model():
    """A Weibull-Power accelerated life model at three stresses."""
    np.random.seed(0)
    Z = np.repeat([1.0, 2.0, 3.0], 30)
    x = Weibull.random(90, 10, 2) * Z**-1.0
    return AcceleratedLife(Weibull, Power).fit(x, Z)


def rossi_with_censoring():
    """The Rossi recidivism data with a ``censored`` column.

    ``arrest`` is 1 for an arrest (#479); the censoring flag is
    ``1 - arrest``.
    """
    df = load_rossi_static()
    return df.assign(censored=1 - df["arrest"])


def competing_risks_regression_data(seed=1, n=120):
    """Two causes with proportional hazards on two covariates, censored:
    ``(x, Z, e)`` with ``None`` for a censored row."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, 2))
    t1 = rng.exponential(1 / (0.2 * np.exp(Z @ [0.5, -0.3])))
    t2 = rng.exponential(1 / (0.1 * np.exp(Z @ [-0.4, 0.2])))
    tc = rng.exponential(8, n)
    x = np.minimum.reduce([t1, t2, tc])
    e = np.where(tc < np.minimum(t1, t2), None, np.where(t1 < t2, 1, 2))
    return x, Z, e.astype(object)


# ---------------------------------------------------------------------------
# Recurrent events
# ---------------------------------------------------------------------------

# Two repairable items, each observed to 60 (a censoring row closes it).
REPAIR_FLEET_X = [3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60]
REPAIR_FLEET_I = [1] * 6 + [2] * 5
REPAIR_FLEET_C = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]


def exponential_event_times():
    """Forty event times of one item at a constant rate (global seed)."""
    np.random.seed(1)
    return Exponential.random(40, 1e-2).cumsum()


# ---------------------------------------------------------------------------
# Degradation
# ---------------------------------------------------------------------------


def linear_degradation_units(
    n: int = 6, seed: int = 0, noise: float = 0.3
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rising linear units measured at t = 1..8, crossing 15 around t = 14."""
    rng = np.random.default_rng(seed)
    t = np.arange(1.0, 9.0)
    xs, ys, ids = [], [], []
    for u in range(n):
        b = rng.normal(1.0, 0.2)
        xs.append(t)
        ys.append(1 + b * t + rng.normal(0, noise, t.size))
        ids.append(np.full(t.size, u))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ids)


def linear_degradation_units_with_extremes() -> (
    tuple[np.ndarray, np.ndarray, np.ndarray]
):
    """The linear units plus one already past 15 at t = 1 (unit 6) and one
    below it trending away (unit 7)."""
    x, y, i = linear_degradation_units()
    rng = np.random.default_rng(1)
    t = np.arange(1.0, 9.0)
    x = np.concatenate([x, t, t])
    y = np.concatenate(
        [
            y,
            16 + t + rng.normal(0, 0.3, t.size),
            5 - 0.5 * t + rng.normal(0, 0.3, t.size),
        ]
    )
    i = np.concatenate([i, np.full(t.size, 6), np.full(t.size, 7)])
    return x, y, i


def linear_degradation_paths(seed=0):
    """Four linear units measured every 100 hours to 1000."""
    rng = np.random.default_rng(seed)
    x = np.tile(np.arange(100, 1100, 100), 4).astype(float)
    slopes = np.repeat([0.31, 0.28, 0.44, 0.37], 10)
    i = np.repeat([1, 2, 3, 4], 10)
    y = 10 + slopes * x + rng.normal(0, 1, x.size)
    return x, y, i


# ---------------------------------------------------------------------------
# Copulas
# ---------------------------------------------------------------------------

WEIBULL_MARGINS = [
    sp.Weibull.from_params([10, 2]),
    sp.Weibull.from_params([20, 3]),
]


# ---------------------------------------------------------------------------
# Weighted data
# ---------------------------------------------------------------------------


def weighted_reference_data():
    """Forty rows with sampling weights, the reference data of the weighted
    fits (``reference/test_weights.py``, ``conformance/test_weights.py``):
    simulated once from ``numpy.random.default_rng(20261029)`` -- two
    covariates, Weibull PH lifetimes, uniform censoring, weights uniform on
    (0.3, 3) rounded to two places, a late entry on a third of the rows --
    and stored here, so that R reads the same numbers. ``d`` is the event
    flag (1 failed), ``c = 1 - d``."""
    # fmt: off
    x = [2.9, 5.8, 4.3, 3.7, 8.3, 2.7, 4.3, 2.2, 1.0, 3.8, 8.8, 8.7, 6.9,
         2.0, 3.2, 3.2, 1.7, 6.3, 6.6, 14.5, 2.1, 2.3, 4.3, 8.3, 0.8, 7.8,
         2.9, 6.1, 7.3, 9.6, 0.1, 3.6, 3.7, 6.1, 1.0, 1.6, 3.9, 3.2, 1.1,
         8.3]
    d = [1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1,
         1, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 0]
    w = [1.82, 1.39, 2.27, 1.96, 0.34, 2.47, 1.59, 0.58, 1.79, 0.45, 1.18,
         1.56, 2.73, 2.24, 2.29, 1.96, 1.34, 2.88, 0.77, 1.23, 1.89, 2.03,
         1.67, 2.51, 0.99, 1.73, 2.96, 0.36, 1.33, 0.87, 1.32, 1.61, 1.57,
         1.36, 0.81, 2.89, 2.25, 1.37, 1.01, 0.53]
    z1 = [0, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1,
          0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0]
    z2 = [1.3, 0.36, -1.35, -1.95, -0.22, 0.76, -0.02, 0.05, 0.02, 0.74,
          -0.47, -0.32, 0.54, 1.19, 0.19, 0.07, 1.69, -0.24, -1.33, -1.1,
          0.2, 0.89, 0.76, -1.8, 0.38, -0.98, -0.31, -1.37, -1.09, -1.58,
          -0.21, 0.09, 1.69, 0.56, -0.05, 0.71, 0.38, -0.55, 1.21,
          -0.69]
    tl = [0.0, 0.0, 0.5, 0.3, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
          0.9, 0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.7, 0.5, 0.6, 0.0, 0.0,
          0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.1,
          0.4]
    # fmt: on
    d_arr = np.array(d)
    return {
        "x": np.array(x),
        "c": 1 - d_arr,
        "d": d_arr,
        "w": np.array(w),
        "Z": np.column_stack([z1, z2]).astype(float),
        "tl": np.array(tl),
    }


#: The 0.1% critical one-sample Kolmogorov-Smirnov distance for 20,000
#: draws (#285); conservative for a step distribution.
KS_BAND_20000 = float(kstwo.ppf(0.999, 20_000))


def ks_distance(draws, ff):
    """The one-sample Kolmogorov-Smirnov distance of ``draws`` from a
    model's ``ff`` (a function of the times): the supremum over every time
    of ``|ECDF - ff|``: at each distinct
    finite draw (right limits), just before it (left limits, where a step
    model's curve may jump with no draw there), and beyond the last
    (where the share of ``inf`` draws meets the curve's end)."""
    finite = np.sort(draws[np.isfinite(draws)])
    times, counts = np.unique(finite, return_counts=True)
    n = draws.size
    ecdf = np.cumsum(counts) / n
    before = np.concatenate([[0.0], ecdf[:-1]])
    left = np.nextafter(times, -np.inf)
    F_right = np.asarray(ff(times), dtype=float)
    F_left = np.asarray(ff(left), dtype=float)
    # Beyond the last finite draw: a step curve holds there, and a
    # continuous one is already within ``1 - ff`` of its last value.
    end = times[-1] + abs(times[-1]) + 1.0 if times.size else 1.0
    F_end = float(np.asarray(ff(np.array([end])), dtype=float)[0])
    gaps = np.concatenate(
        [
            np.abs(ecdf - F_right),
            np.abs(before - F_left),
            [abs((ecdf[-1] if ecdf.size else 0.0) - F_end)],
        ]
    )
    return float(np.max(gaps))


#: How far a computed ``ff`` may fall below its value at an earlier time
#: (or rise above its value at a later one) before
#: :func:`ks_distance_bracketed` stops trusting its brackets. A predictive
#: ``ff`` is a non-decreasing function of time, and its computed values
#: are too except for roundings: about 1e-16 for a probability, a few
#: dozen of them for a weighted sum of a few hundred thousand terms. 1e-9
#: is millions of those; it widens every bracket, so it costs evaluations
#: but never changes the distance (see the function).
MONOTONE_SLACK = 1e-9


def ks_distance_bracketed(draws, ff, start=64, band=0.0):
    """:func:`ks_distance`, the supremum over every time, with ``ff``
    evaluated at only as many times as it takes to know it.

    :func:`ks_distance` takes the largest of ``|e_j - ff(s_j)|`` over a
    sorted list of times ``s_j``: each distinct finite draw (with the
    ECDF there as ``e_j``), the double just before it (with the ECDF
    just before it), and one time past the last. ``ff`` is
    non-decreasing, so at a time between two at which it is known,
    ``s_a < s_j < s_b``, it lies between ``ff(s_a)`` and ``ff(s_b)``, and
    the gap there is at most ``max(e_j - ff(s_a), ff(s_b) - e_j)``. A time
    whose bound is no more than the largest gap already known cannot be
    the supremum and is never evaluated; every other one is, by halving
    the brackets until none is left. The result is the largest gap over
    every time, exactly the number :func:`ks_distance` gives (each time's
    ``ff`` is the same number whichever other times it is evaluated
    with), from ``ff`` at ``start`` times evenly spaced in the list and
    the few near the supremum.

    The brackets are widened by :data:`MONOTONE_SLACK` against roundings
    that make the computed ``ff`` fall back by an ulp or two, and the
    values it does evaluate are checked to be in order to within half of
    that, so the assumption that makes the bound hold is itself tested.

    With a ``band``, for a test that asks only whether the distance is
    within it, the search ends as soon as every bracket is: the result is
    then the largest gap met, and the distance is somewhere from that to the
    band. A distance beyond the band is found in full, as without one.
    """
    finite = np.sort(draws[np.isfinite(draws)])
    times, counts = np.unique(finite, return_counts=True)
    n = draws.size
    ecdf = np.cumsum(counts) / n
    before = np.concatenate([[0.0], ecdf[:-1]])
    end = times[-1] + abs(times[-1]) + 1.0 if times.size else 1.0
    # the times in order, each with the ECDF it is compared with
    s = np.r_[
        np.column_stack([np.nextafter(times, -np.inf), times]).ravel(), end
    ]
    e = np.r_[
        np.column_stack([before, ecdf]).ravel(),
        ecdf[-1] if ecdf.size else 0.0,
    ]
    F = np.full(s.size, np.nan)
    known = np.zeros(s.size, dtype=bool)

    def evaluate(idx):
        idx = np.unique(idx)
        F[idx] = np.asarray(ff(s[idx]), dtype=float)
        known[idx] = True

    evaluate(
        np.linspace(0, s.size - 1, min(start, s.size)).round().astype(int)
    )
    while True:
        at = np.flatnonzero(known)
        fall = float(np.max(F[at][:-1] - F[at][1:], initial=0.0))
        assert fall <= MONOTONE_SLACK / 2, (
            f"ff falls by {fall:.3g} between evaluated times: the "
            "brackets assume it does not"
        )
        D = float(np.max(np.abs(e[at] - F[at])))
        todo = np.flatnonzero(~known)
        # the known times either side of each unknown one
        cell = np.searchsorted(at, todo)
        lo = F[at[cell - 1]] - MONOTONE_SLACK
        hi = F[at[cell]] + MONOTONE_SLACK
        open_ = np.maximum(e[todo] - lo, hi - e[todo]) > max(D, band)
        if not open_.any():
            return D
        # halve each bracket that may hold the supremum at the middle of
        # its open times
        todo, cell = todo[open_], cell[open_]
        cells = np.unique(cell)
        first = np.searchsorted(cell, cells, side="left")
        last = np.searchsorted(cell, cells, side="right") - 1
        evaluate(todo[(first + last) // 2])


# ---------------------------------------------------------------------------
# Bootstrap resamples given, not drawn
# ---------------------------------------------------------------------------


def script_resamples(monkeypatch, drawn):
    """Make every case bootstrap draw the resamples ``drawn``, in order
    (each the row of each drawn unit, or, for a bootstrap of subjects or
    clusters, the code of each one drawn), instead of random ones: a
    resample can then leave out a chosen unit for certain. The list is
    drawn once through: call this again before each bootstrap (a hand
    refit, then the model's own), so that each sees the same resamples."""
    from surpyval._bootstrap import Resample, Resampling

    queue = iter([np.asarray(d, dtype=np.int64) for d in drawn])

    def draw(self, rng):
        d = next(queue)
        if self.units is not None:
            times = np.bincount(d, minlength=int(self.units.max()) + 1)
            return Resample(self.counts * times[self.units], d)
        return Resample(np.bincount(d, minlength=self.counts.size), d)

    monkeypatch.setattr(Resampling, "draw", draw)


def without(unit, n_units, n_with, n_without, other=None):
    """``n_without`` resamples of ``n_units`` units that leave out
    ``unit`` (drawing ``other`` in its place: by default unit 0, or 1 if
    ``unit`` is 0), then ``n_with`` of every unit once: a chosen share of
    refits that lack whatever only ``unit`` gives."""
    if other is None:
        other = 1 if unit == 0 else 0
    out = [np.where(np.arange(n_units) == unit, other, np.arange(n_units))]
    return out * n_without + [np.arange(n_units)] * n_with


def textbook_bca(draws, estimate, jackknife, alpha_ci=0.05, bound="two-sided"):
    """Efron's BCa interval of one statistic, written from the textbook
    and nothing of the package's: ``draws`` the bootstrap replicates,
    ``estimate`` the statistic on the data, ``jackknife`` the statistic
    with each unit left out in turn (one value per unit, repeated for a
    row of count ``n``).

    Efron (1987, JASA 82); Efron & Tibshirani (1993), eq. 14.10 and
    14.15: ``z0 = Phi^-1(#{theta* < theta_hat} / B)``, ``a = sum (mean -
    theta_i)^3 / (6 [sum (mean - theta_i)^2]^(3/2))``, each end the
    replicates' quantile at ``Phi(z0 + (z0 + z) / (1 - a (z0 + z)))``,
    read at the ``(B + 1) p``-th smallest (Davison & Hinkley 1997,
    section 5.2.2; numpy's ``"weibull"`` rule)."""
    from scipy.stats import norm

    draws = np.asarray(draws, dtype=float)
    jackknife = np.asarray(jackknife, dtype=float)
    z0 = norm.ppf(np.mean(draws < estimate))
    d = jackknife.mean() - jackknife
    a = np.sum(d**3) / (6.0 * np.sum(d**2) ** 1.5)
    tails = {
        "two-sided": [alpha_ci / 2, 1 - alpha_ci / 2],
        "lower": [alpha_ci],
        "upper": [1 - alpha_ci],
    }[bound]
    out = []
    for tail in tails:
        z = z0 + norm.ppf(tail)
        level = norm.cdf(z0 + z / (1 - a * z))
        out.append(np.quantile(draws, level, method="weibull"))
    return np.array(out) if bound == "two-sided" else out[0]


def aliased_answer(call, names):
    """Run ``call()`` (a bound on coefficients the fit aliased) recording
    every warning, check that exactly one of them is the aliasing
    warning and that it names each of ``names`` (one: the coefficient
    asked for; several: a table's aliased rows) and says what to do, and
    return ``(answer, the other warnings' texts)``."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = call()
    texts = [str(w.message) for w in caught]
    found = [t for t in texts if "was not estimated" in t]
    assert len(found) == 1, texts
    if len(names) == 1:
        start = f"The coefficient {names[0]!r} was not estimated: its"
        assert found[0].startswith(start), found[0]
        assert "Remove the column from Z" in found[0], found[0]
    else:
        listed = ", ".join(repr(name) for name in names)
        assert found[0].startswith(
            f"The coefficients {listed} were not estimated: their"
        ), found[0]
        assert "Remove the columns from Z" in found[0], found[0]
    return out, [t for t in texts if t not in found]


class LikelihoodsKept:
    """The log-likelihoods of one distribution's data, kept from one fit and
    one test to the next, for tests that ask much the same of fits to the
    same data. Only this is kept: a function of the data and the parameters
    alone, by the bytes of all of them. Every search is made in full, and
    comes to the same numbers to the last bit."""

    def __init__(self) -> None:
        self.kept: dict = {}
        self.data: dict = {}
        # (each distribution asked of, so that no other gets its id)
        self.dists: dict = {}

    def _of(self, data):
        """The bytes of a data object, worked out once for each."""
        found = self.data.get(id(data))
        if found is None or found[0] is not data:
            # (the counts that a likelihood adds up are those of the split
            # rows, which weights have changed)
            rows = [data.x, data.c, data.n, data.t]
            rows += [data.n_o, data.n_r, data.n_l, data.n_i, data.n_t_unique]
            arrays = [np.asarray(row) for row in rows]
            key = tuple((a.dtype.str, a.shape, a.tobytes()) for a in arrays)
            # (kept with it, so that no other gets its id)
            found = self.data[id(data)] = (data, key)
        return found[1]

    def _asked(self, of, params, work):
        if any(isbox(p) for p in params):
            return work()
        kept = self.kept.setdefault(of, {})
        at = np.array(params, dtype=float).tobytes()
        if at not in kept:
            kept[at] = work()
        return kept[at]

    def use(self, monkeypatch):
        """Keep them for as long as ``monkeypatch`` holds."""
        from surpyval.univariate.parametric import _likelihood_ratio as lr
        from surpyval.univariate.parametric.parametric_fitter import (
            ParametricFitter,
        )

        full, lean = ParametricFitter._neg_ll_func, lr._lean_neg_ll

        def full_kept(dist, data, *params, hr=1.0):
            self.dists[id(dist)] = dist
            return self._asked(
                ("full", id(dist), self._of(data)),
                (*params, hr),
                lambda: full(dist, data, *params, hr=hr),
            )

        def lean_kept(dist, rows, theta):
            *_, extra, data = rows
            self.dists[id(dist)] = dist
            return self._asked(
                ("lean", id(dist), self._of(data)),
                (*theta, *extra),
                lambda: lean(dist, rows, theta),
            )

        monkeypatch.setattr(ParametricFitter, "_neg_ll_func", full_kept)
        monkeypatch.setattr(lr, "_lean_neg_ll", lean_kept)


def keeping_likelihoods():
    """A fixture for a module whose tests ask likelihood-ratio bounds of fits
    to the same data: their log-likelihoods are kept from one test to the
    next (:class:`LikelihoodsKept`), and dropped after the last."""

    @pytest.fixture(scope="module", autouse=True)
    def likelihoods_kept():
        with pytest.MonkeyPatch.context() as patched:
            LikelihoodsKept().use(patched)
            yield

    return likelihoods_kept
