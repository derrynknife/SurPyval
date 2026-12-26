"""The ceiling of additive hazards with a Weibull baseline, over every shape,
scale and coefficient (``docs/proofs/additive_weibull.rst``)."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.regression.additive_hazards import (
    _shape_ceiling as sc,
)
from surpyval.utils.enclosures import Iv


def _data(seed):
    rng = np.random.default_rng([91, seed])
    n = int(rng.integers(8, 80))
    Z = [
        rng.integers(0, 2, n).astype(float),
        rng.normal(size=n),
        rng.uniform(0, 1, n) * rng.integers(0, 2, n),
        rng.integers(-1, 2, n).astype(float),
    ][seed % 4]
    x = np.minimum(
        rng.weibull(rng.uniform(0.6, 4), n) * 5,
        rng.exponential(size=n) / (0.01 + 0.1 * np.abs(Z)),
    )
    if seed % 3 == 0:
        x = np.round(x, 1) + 0.1
    cut = np.quantile(x, rng.uniform(0.6, 1))
    c = (x > cut).astype(int)
    counts = rng.integers(1, 4, n) if seed % 5 == 0 else np.ones(n, dtype=int)
    return np.minimum(x, cut), Z, c, counts, rng


def _fit(x, Z, c=None, n=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.WeibullAH.fit(x, np.reshape(Z, (len(x), -1)), c=c, n=n)


def _rows(x, Z, failed, n=None):
    x = np.asarray(x, dtype=float)
    n = np.ones(x.size) if n is None else np.asarray(n, dtype=float)
    Z = np.asarray(Z, dtype=float).reshape(x.size, -1)
    return sc.Rows(x, np.asarray(failed, dtype=bool), n, Z)


@pytest.mark.parametrize("seed", range(16))
def test_nothing_that_is_tried_is_above_the_ceiling(seed):
    x, Z, c, n, rng = _data(seed)
    model = _fit(x, Z, c, n)
    found = sc.check_shapes(model)
    assert found.gap is not None and found.gap <= 1e-6
    rows, level = sc.rows_of(model), -model.neg_ll()
    tried = 0
    for _ in range(100):
        s = model.params[1] * np.exp(rng.normal() * rng.choice([0.01, 0.2, 1]))
        p = sc.best_at(rows, s)
        if p is None:
            continue
        p = p * (1 + rng.normal(size=2) * rng.choice([0, 1e-6, 1e-3]))
        value = sc.log_likelihood(rows, s, p[0], p[1:]).lo
        tried += np.isfinite(value)
        assert value <= level + found.gap + 1e-9
    assert tried > 50


def test_the_value_is_the_packages():
    x, Z, c, n, _ = _data(3)
    model = _fit(x, Z, c, n)
    alpha, shape, beta = model.params
    got = sc.log_likelihood(
        sc.rows_of(model), shape, (x.max() / alpha) ** shape, [beta]
    )
    assert got.lo <= -model.neg_ll() + 1e-9 and got.hi - got.lo < 1e-9
    assert got.hi >= -model.neg_ll() - 1e-9


@pytest.mark.parametrize("seed", range(4))
def test_a_worse_fit_is_told(seed):
    x, Z, c, n, _ = _data(seed)
    model = _fit(x, Z, c, n)
    rows, s = sc.rows_of(model), 1.4 * model.params[1]
    p = sc.best_at(rows, s)
    level = float(sc.log_likelihood(rows, s, p[0], p[1:]).lo)
    found = sc.ceiling(rows, s, level)
    assert found.gap is None and found.reason == "higher"
    p = sc.best_at(rows, found.shape)
    assert sc.log_likelihood(rows, found.shape, p[0], p[1:]).lo > level


@pytest.mark.parametrize("p", [1, 2, 3])
def test_a_range_of_shapes_with_any_covariates(p):
    """Theorem 2 against the best at shapes inside the range."""
    rng = np.random.default_rng([92, p])
    for _ in range(10):
        Z = rng.normal(size=(50, p))
        x = 4.0 * rng.weibull(rng.uniform(0.7, 3), 50) + 0.01
        rows = _rows(x, Z, rng.uniform(size=50) < 0.8)
        s = np.exp(rng.uniform(-1, 1.5))
        at = sc.best_at(rows, s)
        q = sc._multipliers(rows, at, s)
        best = sc.log_likelihood(rows, s, at[0], at[1:])
        for width in (0.0, 1e-4, 1e-2):
            lo, hi = np.array([s * (1 - width)]), np.array([s * (1 + width)])
            top = sc.over_ranges(
                rows, lo, hi, sc._Set(q[0][None], q[1][None])
            )[0]
            assert np.isfinite(top) or width == 1e-2
            if width == 0:
                assert best.lo <= top <= best.hi + 2e-7
            for inside in rng.uniform(lo[0], hi[0], 5):
                p_in = sc.best_at(rows, inside)
                there = sc.log_likelihood(rows, inside, p_in[0], p_in[1:])
                assert there.lo <= top


def test_multipliers_that_do_not_balance_are_mended_or_refused():
    """What the multipliers are is not relied on."""
    x, Z, c, n, rng = _data(1)
    rows = _rows(x, Z, c == 0, n)
    s = 1.3
    best = sc.log_likelihood(
        rows, s, *(lambda p: (p[0], p[1:]))(sc.best_at(rows, s))
    )
    q = sc._multipliers(rows, sc.best_at(rows, s), s)
    for size in (1e-3, 0.03, 0.3, 3.0):
        off = [a * np.exp(size * rng.normal(size=a.size)) for a in q]
        top = sc.over_ranges(
            rows,
            np.array([s]),
            np.array([s]),
            sc._Set(off[0][None], off[1][None]),
        )[0]
        assert top >= best.lo


def test_the_two_ends():
    """Theorems 3 and 4 against the best at shapes past the ends."""
    seen = 0
    for seed in range(12):
        x, Z, c, n, _ = _data(seed)
        rows = _rows(x, Z, c == 0, n)
        for late in sc.late_balances(rows)[:2]:
            for S in (2.0, 5.0, 15.0):
                top = sc.far_up(rows, S, late)
                for s in (S, 1.1 * S, 2.0 * S):
                    p = sc.best_at(rows, s)
                    if p is None or not np.isfinite(top):
                        continue
                    seen += 1
                    assert sc.log_likelihood(rows, s, p[0], p[1:]).lo <= top
        q = sc._multipliers(rows, sc.best_at(rows, 0.2), 0.2)
        low = sc.next_to_0(rows, 0.1, q)
        for s in (0.1, 0.05, 0.01):
            p = sc.best_at(rows, s)
            assert sc.log_likelihood(rows, s, p[0], p[1:]).lo <= low
    assert seen > 30


def test_a_last_unit_that_nothing_balances():
    """Its hazard can be brought to 0 by its covariate: no ceiling is
    claimed, and with a late failure there is none."""
    x = [1.0, 2.0, 3.0, 4.0, 6.0]
    model = _fit(x, [0.0, 0, 0, 0, 1], [0, 0, 0, 0, 0])
    found = sc.check_shapes(model)
    assert found.gap is None and "no balance" in found.reason


def test_what_is_not_covered():
    x, Z, c, n, _ = _data(0)
    more = _fit(x, np.c_[Z, x[::-1]], c, n)
    assert "more than one" in sc.check_shapes(more).reason
    left = np.where(np.arange(x.size) == 2, -1, c)
    assert "found failed" in sc.check_shapes(_fit(x, Z, left, n)).reason
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        other = sp.LogNormalAH.fit(x, Z[:, None], c=c, n=n)
        ph = sp.WeibullPH.fit(x, Z[:, None], c=c, n=n)
    assert "Weibull" in sc.check_shapes(other).reason
    assert "additive" in sc.check_shapes(ph).reason


def test_the_log_likelihood_is_unknown_off_the_support():
    rows = _rows([1.0, 2.0], [0.0, 1.0], [True, True])
    assert sc.log_likelihood(rows, 1.0, 1.0, [-5.0]).lo == -np.inf
    assert isinstance(rows.y, Iv)
