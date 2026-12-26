"""The ceiling of additive hazards with a Weibull baseline, over every shape,
scale and coefficient (``docs/proofs/additive_weibull.rst``)."""

import warnings
from fractions import Fraction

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


def _fit(x, Z, c=None, n=None, w=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.WeibullAH.fit(x, np.reshape(Z, (len(x), -1)), c=c, n=n, w=w)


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
        early = sc.early_balances(rows)
        for late in sc.late_balances(rows)[:2]:
            for S in (2.0, 5.0, 15.0):
                top = sc.far_up(rows, S, late, early)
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


@pytest.mark.parametrize("weight", [None, 0.5, 3.0])
@pytest.mark.parametrize("short", [0.0, 0.01])
def test_a_fit_past_the_edge_by_a_rounding(weight, short):
    """The log-likelihood that is reported has the weights as given."""
    x = [1.2, 2, 2.9, 3.1, 4.4, 5, 1, 1.7, 2.2, 6]
    Z = [0.0] * 6 + [1.0] * 3 + [0.0]
    w = None if weight is None else np.full(10, weight)
    model = _fit(x, Z, [0] * 6 + [1] * 4, w=w)
    assert model.held_at is not None
    model.params[2] *= 1 + 1e-8
    model._neg_ll += short * (weight or 1.0)
    found = sc.check_shapes(model)
    if short:
        assert found.gap is None and found.reason == "higher"
    else:
        assert found.gap is not None and found.gap < 1e-6 * (weight or 1.0)


@pytest.mark.parametrize("p", [2, 4])
@pytest.mark.parametrize("seed", range(4))
def test_more_than_one_covariate(p, seed):
    rng = np.random.default_rng([94, seed])
    n = int(rng.integers(15, 90))
    Z = [
        rng.normal(size=(n, p)),
        rng.integers(0, 2, (n, p)).astype(float),
        np.eye(p + 1)[rng.integers(0, p + 1, n)][:, 1:],
    ][seed % 3]
    x = np.minimum(
        rng.weibull(rng.uniform(0.6, 4), n) * 5,
        rng.exponential(size=n) / (0.01 + 0.1 * np.abs(Z).sum(axis=1)),
    )
    cut = np.quantile(x, rng.uniform(0.6, 1))
    model = _fit(np.minimum(x, cut), Z, (x > cut).astype(int))
    found = sc.check_shapes(model)
    assert found.gap is not None or "balance" in found.reason
    if found.gap is None:
        return
    rows, level = sc.rows_of(model), -model.neg_ll()
    for _ in range(40):
        s = model.params[1] * np.exp(rng.normal() * rng.choice([0.01, 0.5]))
        at = sc.best_at(rows, s)
        if at is not None:
            value = sc.log_likelihood(rows, s, at[0], at[1:]).lo
            assert value <= level + found.gap + 1e-9


def test_a_balance_is_exact():
    rng = np.random.default_rng(95)
    seen = 0
    for p in (1, 2, 3):
        for _ in range(10):
            Z = rng.normal(size=(20, p)) * 10.0 ** rng.integers(-3, 3, p)
            rows = _rows(np.arange(1.0, 21), Z, np.ones(20))
            found = sc.balance_of(rows, 4, np.arange(20), np.ones(20))
            if found is None:
                continue
            seen += 1
            assert found.units[0] == 4 and found.weights[0] == 1
            assert all(w > 0 for w in found.weights)
            for j in range(p):
                assert (
                    sum(
                        w * Fraction(float(Z[u, j]))
                        for u, w in zip(found.units, found.weights)
                    )
                    == 0
                )
    assert seen > 20


def test_two_peaks_over_the_shapes():
    """The example of the page: the best at a shape of 1.2 is lower than at
    0.6 and at 2.35, by ranges, and nothing is above the higher of those
    beyond what the code reports."""
    rows = _rows(
        [0.1, 1, 9, 10, 10], [1, 0, 0, 0, 1], np.ones(5), [4, 1, 2, 2, 1]
    )

    def at_least(s):
        p = sc.best_at(rows, s)
        return sc.log_likelihood(rows, s, p[0], p[1:]).lo

    p = sc.best_at(rows, 1.2)
    q = sc._multipliers(rows, p, 1.2)
    middle = np.array([1.2])
    top = sc.over_ranges(
        rows, middle, middle, sc._Set(q[0][None], q[1][None])
    )[0]
    assert at_least(0.6) > -23.39 and at_least(2.35) > -23.39
    assert top < -23.8


def test_covariates_too_far_apart_have_no_balance():
    """The weight that balances them is above the largest double."""
    for p in (1, 2):
        Z = np.array([[1e200, 0.0], [-1e-200, 0.0], [0.0, 1.0]])[:, :p]
        rows = _rows([1.0, 2.0, 3.0], Z, np.ones(3))
        assert sc.balance_of(rows, 0, np.arange(3), np.ones(3)) is None


def _gompertz(seed, p=1):
    from surpyval.univariate.regression import AdditiveHazardsFitter

    rng = np.random.default_rng([96, seed])
    n = int(rng.integers(10, 80))
    Z = [
        rng.normal(size=(n, p)),
        rng.integers(0, 2, (n, p)).astype(float),
    ][seed % 2]
    growth = rng.choice([-0.3, 0.05, 0.4, 1.5])
    inside = 1 + growth * rng.exponential(size=n) / rng.uniform(0.02, 0.4)
    life = np.where(
        inside > 0, np.log(np.maximum(inside, 1e-9)) / growth, 30.0
    )
    other = rng.exponential(size=n) / (0.01 + 0.1 * np.abs(Z).sum(axis=1))
    x = np.minimum(np.minimum(life, 30.0), other) + 0.01
    cut = np.quantile(x, rng.uniform(0.6, 0.95))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = AdditiveHazardsFitter.create(sp.Gompertz).fit(
            np.minimum(x, cut), Z, c=(x > cut).astype(int)
        )
    return model, rng


@pytest.mark.parametrize("seed", range(10))
def test_a_gompertz_baseline(seed):
    """Rising and falling hazards; and theorems 8 and 9 past the ends."""
    model, rng = _gompertz(seed)
    found = sc.check_shapes(model)
    assert found.gap is not None and found.gap <= 1e-6
    rows, level = sc.rows_of(model), -model.neg_ll()
    last = rows.x.max()
    late = sc.late_balances(rows)[0]
    early = sc.early_balances(rows)
    first = sc.early_balances(rows, last=False)
    for _ in range(40):
        s = model.params[0] * last * np.exp(rng.normal() * 0.3)
        s += rng.choice([0, 1]) * rng.normal() * 5
        mine = rows._replace(law=sc.RISING if s >= 0 else sc.FALLING)
        at = sc.best_at(mine, abs(s))
        if at is None:
            continue
        value = sc.log_likelihood(mine, abs(s), at[0], at[1:]).lo
        assert value <= level + found.gap + 1e-9
        for S in (abs(s), 0.7 * abs(s)):
            if s >= 0:
                assert value <= sc.gompertz_up(mine, S, late, early)
            else:
                assert value <= sc.gompertz_down(mine, S, late, first)


@pytest.mark.parametrize("growth", [0.2, -0.2, 1.5, -3.0, 1e-9, 0.0])
def test_the_gompertz_functions(growth):
    x = np.array([0.5, 1.0, 3.0, 7.0])
    law = sc.RISING if growth >= 0 else sc.FALLING
    t = sp.Gompertz.Hf(7.0, growth, 0.1)
    a, b = law.numbers(x, abs(growth) * 7)
    np.testing.assert_allclose(a * t, sp.Gompertz.hf(x, growth, 0.1), 1e-12)
    np.testing.assert_allclose(b * t, sp.Gompertz.Hf(x, growth, 0.1), 1e-12)
    for found, near in zip(
        law.parts(x, law.ages(x), Iv(abs(growth) * 7)), (a, b)
    ):
        assert np.all(found.lo <= near * (1 + 1e-15))
        assert np.all(near * (1 - 1e-15) <= found.hi)
        assert np.all(found.hi - found.lo < 1e-12)


def test_a_worse_gompertz_is_told():
    model, _ = _gompertz(2)
    model.params[0] += 0.3
    rows = sc.rows_of(model)
    s = model.params[0] * rows.x.max()
    mine = rows._replace(law=sc.RISING if s >= 0 else sc.FALLING)
    at = sc.best_at(mine, abs(s))
    level = float(sc.log_likelihood(mine, abs(s), at[0], at[1:]).lo)
    found = sc.ceiling(mine, s, level)
    assert found.gap is None and found.reason == "higher"
    mine = rows._replace(law=sc.RISING if found.shape >= 0 else sc.FALLING)
    at = sc.best_at(mine, abs(found.shape))
    value = sc.log_likelihood(mine, abs(found.shape), at[0], at[1:])
    assert value.lo > level


def test_both_half_lines_are_searched():
    """Each law from 0 to its own far end."""
    model, _ = _gompertz(1)
    rows, last = sc.rows_of(model), sc.rows_of(model).x.max()
    level = -float(model.neg_ll())
    ends = sc._gompertz_ends(rows, model.params[0] * last, level)
    assert [one.rows.law for one in ends] == [sc.RISING, sc.FALLING]
    for one in ends:
        assert one.grid[0] == 0 and one.grid[-1] >= 2
        assert np.all(np.diff(one.grid) > 0) and one.top <= level


@pytest.mark.parametrize("falls", [True, False])
def test_the_best_on_the_other_half_line(falls):
    """A constant hazard is the best of the half line that does not hold the
    best answer: asked of from there, the other one has to be seen."""
    rng = np.random.default_rng([97, falls])
    x = 5.0 * rng.weibull(0.6 if falls else 2.5, 60) + 0.01
    # (of either sign, so that any unit is balanced)
    Z = 2.0 * rng.integers(0, 2, 60) - 1
    rows = _rows(x, Z, np.ones(60))
    mine, other = (sc.RISING, sc.FALLING) if falls else (sc.FALLING, sc.RISING)

    def best(law, s):
        row = rows._replace(law=law)
        p = sc.best_at(row, s)
        return float(sc.log_likelihood(row, s, p[0], p[1:]).lo)

    level = best(mine, 0.0)
    for s in (0.01, 0.1, 0.5, 2.0):
        assert best(mine, s) < level
    assert best(other, 0.5) > level + 0.1
    found = sc.ceiling(rows._replace(law=mine), 0.0, level)
    assert found.gap is None and found.reason == "higher"
    assert (found.shape < 0) == falls


def test_a_model_without_its_data():
    model, _ = _gompertz(1)
    model.data = None
    assert "data" in sc.check_shapes(model).reason
