"""Distributional fits of exact failures with one row of many units: there is
a maximum or there is none by an inequality in the data, and the fit does not
say that there is none where there is one."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

import surpyval as sp
from surpyval.univariate.regression import _fit_skeleton as skeleton
from surpyval.univariate.regression.distributional import fitter as fits


def _data(seed, heavy, n=6):
    rng = np.random.default_rng([31, seed])
    Z = rng.normal(size=(n, 1)).round(2)
    x = (20 + 2 * Z[:, 0] + 3 * np.log(rng.exponential(size=n))).round(3)
    count = np.ones(n, dtype=int)
    count[int(rng.integers(n))] = heavy
    return x, Z, count


def _no_limit(z, count):
    """Whether the likelihood of a location and a log scale that are linear in
    ``z`` rises without end (no two rows with one ``z``).

    It does only where the scale falls to 0 at some rows, which the line of
    the locations then has to go through: one or two of them, at one end. The
    log scale is then ``d (z - z0)``, best with ``z0`` at the next row, and
    the log-likelihood less the sum of ``count * log scale`` is bounded."""
    for sign in (1, -1):
        order = np.argsort(sign * z)
        u, w = sign * z[order], count[order]
        for s in (1, 2):
            falls = np.sum(w[:s] * (u[s] - u[:s]))
            if falls > np.sum(w[s:] * (u[s:] - u[s])):
                return True
    return False


def _words(model):
    return " ".join(repr(model).split())


def _quiet(fitter, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitter.fit(*args, **kwargs)


# (the search stops 0, 32 and 1,303 below the maximum)
@pytest.mark.parametrize("seed, heavy", [(12, 1), (18, 1700), (15, 3000)])
def test_a_search_that_stopped_short_has_not_run_off(seed, heavy):
    x, Z, count = _data(seed, heavy)
    z = Z[:, 0]
    assert not _no_limit(z, count)
    model = _quiet(sp.Distributional(sp.Gumbel), x, Z, n=count)
    assert model.maximum == "not proven"

    def negative(q):
        log_scale = q[1] + q[3] * z
        with np.errstate(over="ignore"):
            y = (x - q[0] - q[2] * z) * np.exp(-log_scale)
            return np.sum(count * (log_scale - y + np.exp(y)))

    rng = np.random.default_rng(1)
    p = model.params
    at = np.array([p[0], np.log(p[1]), p[2], p[3]])
    if negative(at) > model.neg_ll() + 1:
        at[2] *= -1
    assert negative(at) == pytest.approx(model.neg_ll(), rel=1e-9)
    for start in (at, at * (1 + 0.1 * rng.normal(size=4))):
        for _ in range(4):
            found = minimize(
                negative,
                start,
                method="Nelder-Mead",
                options={"xatol": 1e-12, "fatol": 1e-12, "maxiter": 9000},
            )
            start = found.x
        assert found.fun > model.neg_ll() - 1e-6 * abs(model.neg_ll())


# (the search stops 290,114 and 11,088 below the maximum: beside the first a
# log-likelihood of 4 million leaves no digits for the last of the climb; the
# second's profile rises for eight units and only then falls)
@pytest.mark.parametrize(
    "name, seed, log_times, least",
    [("Weibull", [52, 3], True, 4_320_086), ("Logistic", [53, 77], 0, 60_578)],
)
def test_a_profile_that_falls_in_the_end(name, seed, log_times, least):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(5, 15))
    Z = rng.normal(size=(n, 1)).round(2)
    level, spread = (3, 0.5) if log_times else (20, 3)
    x = (level + 2 * Z[:, 0] + rng.normal(size=n) * spread).round(3)
    count = np.ones(n, dtype=int)
    count[int(rng.integers(n))] = int(10 ** rng.uniform(0, 6))
    x = np.exp(x) if log_times else x
    model = _quiet(sp.Distributional(getattr(sp, name)), x, Z, n=count)
    assert model.maximum == "not proven"
    assert -model.neg_ll() > least


@pytest.mark.parametrize("name", ["Gumbel", "Normal", "Logistic"])
def test_none_is_said_only_where_there_is_none(name):
    said = 0
    for seed in range(12):
        for heavy in (1, 100, 20_000):
            x, Z, count = _data(seed, heavy, n=8)
            fitter = sp.Distributional(getattr(sp, name))
            model = _quiet(fitter, x, Z, n=count)
            if model.maximum == "no finite maximum":
                said += 1
                assert _no_limit(Z[:, 0], count), (seed, heavy)
    assert said >= 5


# (the search from the usual start stops on its way up a spike, or, for the
# Gumbel on some processors, arrives at the peak beside it)
@pytest.mark.parametrize(
    "name, seed, heavy",
    [("Normal", 2, 100), ("Logistic", 3, 20_000), ("Gumbel", 6, 20_000)],
)
def test_none_is_said_where_a_stopped_search_is_on_its_way_to_none(
    name, seed, heavy
):
    x, Z, count = _data(seed, heavy, n=8)
    assert _no_limit(Z[:, 0], count)
    fitter = sp.Distributional(getattr(sp, name))
    with warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        model = fitter.fit(x, Z, n=count)
    if name == "Gumbel" and model.maximum == "local maximum":
        assert model.neg_ll() == pytest.approx(-97626.88248, abs=1e-3)
        assert not warned and "no highest point" in _words(model)
        return
    assert model.maximum == "no finite maximum"
    assert "No finite maximum" in str(warned[0].message)
    assert "sigma_coef_0" in str(warned[0].message)
    assert "highest point" not in _words(model)


@pytest.mark.parametrize("heavy", [1700, 10**6])
def test_a_location_alone_always_has_one(heavy):
    for seed in range(6):
        x, Z, count = _data(seed, heavy, n=12)
        model = _quiet(
            sp.Distributional(sp.Gumbel),
            x,
            Z,
            n=count,
            covariates={"mu": [0]},
        )
        assert model.maximum == "verified"


def _first_verdict(monkeypatch, name, seed, heavy, n):
    """The judge's word on the fit's first search, and the likelihood there
    and at the fit's own answer."""
    said = []

    def judge(*args, **kwargs):
        said.append(skeleton.judge_search(*args, **kwargs))
        return said[-1]

    monkeypatch.setattr(fits, "judge_search", judge)
    x, Z, count = _data(seed, heavy, n=n)
    model = _quiet(sp.Distributional(getattr(sp, name)), x, Z, n=count)
    return said[0], _no_limit(Z[:, 0], count), model.neg_ll()


# (the search stops 32 and 1,303 below the maximum, on the side of a ridge)
@pytest.mark.parametrize("seed, heavy", [(18, 1700), (15, 3000)])
def test_a_climb_that_arrives_has_found_a_maximum(monkeypatch, seed, heavy):
    verdict, none, best = _first_verdict(monkeypatch, "Gumbel", seed, heavy, 6)
    assert not none
    assert verdict.maximum != "no finite maximum"
    assert float(verdict.res.fun) == pytest.approx(best, abs=1e-6)


def test_a_climb_that_goes_on_has_found_none(monkeypatch):
    verdict, none, _ = _first_verdict(monkeypatch, "Normal", 2, 100, 8)
    assert none
    assert verdict.maximum == "no finite maximum"
