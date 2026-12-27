"""A degradation model says whether its population fit is a maximum.

The REML search's word was taken, and its "precision loss" for the top. On
one of 60 random data sets of straight paths it had stopped 0.09 short in
log-likelihood, with a variance of the intercepts of 0.136 for 0.214, and said
nothing; one stopped after its first step said nothing either (#1602).
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

import surpyval as sp
from surpyval.degradation import DegradationAnalysis
from surpyval.tests.conformance.test_stopped_searches import stopped_searches

SAID = "did not reach a verified maximum"


def _fit(x, y, i, **how):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = DegradationAnalysis.fit(x, y, i, **how)
    return model, [str(w.message) for w in caught]


def _straight(seed, units=8, readings=8, noise=3.0, slopes=0.05):
    rng = np.random.default_rng([20261225, 581, seed])
    t = np.linspace(100, 1000, readings)
    a, b = rng.normal(10, 3, units), rng.normal(0.3, slopes, units)
    x, i = np.tile(t, units), np.repeat(np.arange(units), readings)
    y = np.repeat(a, readings) + np.repeat(b, readings) * x
    return x, y + rng.normal(0, noise, x.size), i


def _neg_reml(y, t, cov, var):
    """Minus the restricted log-likelihood of units with the same times ``t``
    and readings in the rows of ``y``, written out with no shortcut."""
    X = np.column_stack([np.ones(t.size), t])
    V = X @ cov @ X.T + var * np.eye(t.size)
    inverse = np.linalg.inv(V)
    information = len(y) * X.T @ inverse @ X
    mean = np.linalg.solve(information, X.T @ inverse @ np.sum(y, axis=0))
    off = y - X @ mean
    return 0.5 * (
        len(y) * np.linalg.slogdet(V)[1]
        + np.sum((off @ inverse) * off)
        + np.linalg.slogdet(information)[1]
    )


def _best(y, t, cov, var):
    """The least of it from ``cov`` and ``var`` and from four other places."""

    def of(z):
        root = np.array([[np.exp(z[0]), 0.0], [z[1] / 100, np.exp(z[2])]])
        with np.errstate(all="ignore"):
            try:
                value = _neg_reml(y, t, root @ root.T, np.exp(z[3]))
            except np.linalg.LinAlgError:
                return 1e10
        return value if np.isfinite(value) else 1e10

    root = np.linalg.cholesky(cov + 1e-9 * np.diag(np.diag(cov)))
    at = [np.log(root[0, 0]), 100 * root[1, 0], np.log(root[1, 1])]
    starts = [[*at, np.log(var)]]
    starts += [[a, 0.0, b, np.log(var)] for a in (-1, 1) for b in (-5, -3)]
    how = {"xatol": 1e-9, "fatol": 1e-11, "maxiter": 6000, "maxfev": 6000}
    return min(
        minimize(of, start, method="Nelder-Mead", options=how).fun
        for start in starts
    )


@pytest.mark.parametrize("seed", range(3))
def test_the_population_fit_is_the_best(seed):
    x, y, i = _straight(seed)
    model, said = _fit(x, y, i, threshold=450.0, population_method="reml")
    assert model.maximum == "not proven"
    assert not any(SAID in m for m in said)
    rows, t = y.reshape(8, 8), x[:8]
    cov, var = model.path_param_cov, model.measurement_var
    # (to what a gradient of 1e-4 a reading, the fits' own test, can leave)
    assert _neg_reml(rows, t, cov, var) <= _best(rows, t, cov, var) + 1e-5


def test_a_search_that_stopped_short_in_silence():
    # (drawn as the 47th of the 60)
    rng = np.random.default_rng([20261225, 580, 46])
    m, k = int(rng.integers(4, 15)), int(rng.integers(4, 12))
    t = np.linspace(100, 1000, k)
    slopes = rng.choice([0.0, 0.02, 0.05, 0.1])
    levels = rng.choice([0.0, 1.0, 3.0])
    noise = rng.choice([1.0, 3.0, 8.0])
    a, b = rng.normal(10, levels, m), np.abs(rng.normal(0.3, slopes, m))
    x, i = np.tile(t, m), np.repeat(np.arange(m), k)
    y = np.repeat(a, k) + np.repeat(b, k) * x + rng.normal(0, noise, x.size)
    model, _ = _fit(x, y, i, threshold=450.0, population_method="reml")
    rows, cov, var = y.reshape(m, k), model.path_param_cov, 0.0
    var = model.measurement_var
    found = _neg_reml(rows, t, cov, var)
    assert found <= _best(rows, t, cov, var) + 1e-5
    # where it had stopped
    old = np.array([[0.135772, 0.01317001], [0.01317001, 0.01015869]])
    assert found < _neg_reml(rows, t, old, 10.210688) - 0.09
    assert model.maximum == "not proven"


def test_moments_maximise_nothing():
    x, y, i = _straight(0)
    model, said = _fit(x, y, i, threshold=450.0)
    assert model.maximum == "not applicable"
    # the life distribution's own fit has its own
    assert model.life_model.maximum == "verified"


@pytest.mark.parametrize("method", ["reml", "moments"])
def test_it_is_saved_with_the_model(method):
    x, y, i = _straight(1)
    model, _ = _fit(x, y, i, threshold=450.0, population_method=method)
    saved = model.to_dict()
    assert sp.from_dict(saved).maximum == model.maximum
    # a file from before it was: it is not known, unless nothing was maximised
    del saved["maximum"]
    old = "unknown" if method == "reml" else "not applicable"
    assert sp.from_dict(saved).maximum == old


@pytest.mark.parametrize("path", ["linear", "exponential"])
def test_a_stopped_population_search_says_so(path):
    x, y, i = _straight(2)
    # (not as many readings of each unit, for which the moments, where the
    # search starts, are the answer)
    kept = np.arange(x.size) % 8 < 3 + i % 6
    x, y, i = x[kept], y[kept], i[kept]
    if path == "exponential":
        rng = np.random.default_rng([20261225, 584])
        rate = rng.normal(0.002, 0.0003, 8)[i]
        y = 5 * np.exp(rate * x + rng.normal(0, 0.02, x.size))
    level = {"linear": 450.0, "exponential": 60.0}[path]
    how = {"threshold": level, "path": path, "population_method": "reml"}
    whole, _ = _fit(x, y, i, **how)
    assert whole.maximum == "not proven"
    with stopped_searches():
        model, said = _fit(x, y, i, **how)
    assert model.maximum == "unverified"
    (message,) = [m for m in said if "population of path parameters" in m]
    assert SAID in message and "population_method='moments'" in message


def test_a_population_on_the_boundary_is_a_maximum():
    # Units that differ in nothing but noise: a covariance of 0
    rng = np.random.default_rng([20261225, 582])
    t = np.linspace(100, 1000, 9)
    x, i = np.tile(t, 6), np.repeat(np.arange(6), 9)
    y = 10 + 0.3 * x + rng.normal(0, 3, x.size)
    model, said = _fit(x, y, i, threshold=450.0, population_method="reml")
    assert any("singular" in m for m in said)
    assert model.maximum == "not proven"
    assert not any(SAID in m for m in said)


def _two_stresses(seed):
    """Units whose clock runs 1.6 times faster after 500 on half of them."""
    rng = np.random.default_rng([20261225, 583, seed])
    t = np.linspace(100, 1000, 10)
    x, i = np.tile(t, 8), np.repeat(np.arange(8), 10)
    Z = ((x > 500) & (i % 2 == 1)).astype(float)
    clock = np.where(Z == 1, 500 + 1.6 * (x - 500), x)
    b = np.repeat(rng.normal(0.3, 0.03, 8), 10)
    return x, 10 + b * clock + rng.normal(0, 3, x.size), i, Z.reshape(-1, 1)


def test_the_clock_of_a_step_stress_test_is_checked_too():
    x, y, i, Z = _two_stresses(0)
    how = {"threshold": 450.0, "population_method": "reml"}
    how.update(Z=Z, acceleration="clock", stress_ref=[0.0])
    model, said = _fit(x, y, i, **how)
    assert model.maximum == "not proven"
    assert not any(SAID in m for m in said)
    assert sp.from_dict(model.to_dict()).maximum == "not proven"
    with stopped_searches():
        short, said = _fit(x, y, i, **how)
    assert short.maximum == "unverified"
    assert any(SAID in m for m in said)
