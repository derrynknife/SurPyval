"""The ceiling of additive hazards with a Weibull baseline, over every shape,
scale and coefficient (``docs/proofs/additive_weibull.rst``)."""

import warnings
from fractions import Fraction

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate import regression
from surpyval.univariate.regression.additive_hazards import (
    _shape_ceiling as sc,
)
from surpyval.utils.enclosures import Iv, trusted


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


@pytest.mark.parametrize("seed", range(6))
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


@pytest.mark.parametrize("seed", range(2))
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
    for seed in range(5):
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
    assert seen > 10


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
    assert "left-censored" in sc.check_shapes(_fit(x, Z, left, n)).reason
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


@pytest.mark.parametrize("p, seed", [(2, 0), (2, 1), (2, 2), (4, 0)])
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
        model = regression.AdditiveHazardsFitter.create(sp.Gompertz).fit(
            np.minimum(x, cut), Z, c=(x > cut).astype(int)
        )
    return model, rng


@pytest.mark.parametrize("seed", range(4))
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


# -- each step against its own exact value ------------------------------------


def _late_exact(mp, rows, s, floor):
    """The functions of theorem 11 from the baselines themselves: of a hazard
    1 where the law's unit says so."""
    x = [mp.mpf(float(v)) for v in rows.x]
    e = [mp.mpf(float(v)) for v in rows.e]
    last, first = max(x), min(e)
    edge = [v if v > 0 else u for u, v in zip(x, e)]
    if rows.law in (sc.WEIBULL, sc.NEXT):
        # H = (x / last)^s, or that over s
        by = 1 if rows.law is sc.WEIBULL or s == 0 else s

        def hazard(u):
            return (
                (s if rows.law is sc.WEIBULL else 1)
                * (mp.power(u / last, s) + floor)
                / u
            )

        def between(u, v):
            if s == 0:
                return mp.log(u / v)
            low = mp.power(v / last, s) if v > 0 else mp.mpf(0)
            return (mp.power(u / last, s) - low) / by

    else:
        # H at the last age 1; a falling one times e^{-g first}
        g = s / last * (1 if rows.law is sc.RISING else -1)
        whole = mp.expm1(g * last) / g if g else last
        by = 1 if rows.law is sc.RISING else mp.exp(-g * first)

        def hazard(u):
            return mp.exp(g * u) * by / whole + floor / last

        def between(u, v):
            if not g:
                return (u - v) / whole
            return (mp.exp(g * u) - mp.exp(g * v)) / g / whole * by

    none = rows.law in (sc.NEXT, sc.FALLING)
    return (
        [hazard(u) for u in x],
        [mp.mpf(0)] * len(x) if none else edge,
        [mp.mpf(0) if none else between(u, mp.mpf(0)) + floor for u in edge],
        [between(u, v) for u, v in zip(x, e)],
        [u - v for u, v in zip(x, e)],
    )


def _true_ceiling(mp, rows, by, i, s):
    """``K`` of the multipliers that the ``i``-th plan stands for at the
    shape ``s``, with the balances solved for in 40 digits, and the least of
    them (those of the failures, and all)."""
    size, d = rows.x.size, rows.Z.shape[1] + 1
    x = [mp.mpf(float(v)) for v in rows.x]
    n = [mp.mpf(float(v)) for v in rows.n]
    Z = [[mp.mpf(float(v)) for v in row] for row in rows.Z]
    floor = mp.mpf(float(np.broadcast_to(by.floor, (len(by.c), 1))[i, 0]))
    last = max(x)
    if rows.law in (sc.WEIBULL, sc.NEXT):
        e = [mp.exp(s * mp.log(v / last)) for v in x]
        a = [s * (v + floor) / u for u, v in zip(x, e)]
    else:
        # (the hazard and cumulative hazard over the latter at the last age)
        g = s / last * (1 if rows.law is sc.RISING else -1)
        whole = mp.expm1(g * last) / g
        e = [mp.expm1(g * v) / g / whole for v in x]
        a = [mp.exp(g * v) / whole + floor / last for v in x]
    edge, limit, loss, watched = x, [v + floor for v in e], e, x
    if rows.e is not None:
        a, edge, limit, loss, watched = _late_exact(mp, rows, s, floor)
    G = mp.matrix(d, 2 * size)
    for u in range(size):
        G[0, u], G[0, size + u] = a[u], limit[u]
        for j in range(1, d):
            G[j, u] = Z[u][j - 1]
            G[j, size + u] = edge[u] * Z[u][j - 1]
    ds = s - mp.mpf(float(by.c[i]))
    w = mp.matrix(
        [
            mp.mpf(float(a)) + ds * mp.mpf(float(b))
            for a, b in zip(by.moved[i], by.turned[i])
        ]
    )
    g = mp.matrix(
        [sum(a * b for a, b in zip(n, loss))]
        + [
            sum(n[u] * watched[u] * Z[u][j] for u in range(size))
            for j in range(d - 1)
        ]
    )
    D = mp.matrix(by.D[i].tolist())
    q = w + D * mp.lu_solve(G * D, g - G * w)
    failed = np.flatnonzero(rows.failed)
    least = min(q[int(u)] for u in failed), min(q)
    if not least[0] > 0:
        return None, least
    return -sum(n[u] * (1 + mp.log(q[int(u)] / n[u])) for u in failed), least


@pytest.mark.parametrize(
    "law, late",
    [
        ("WEIBULL", False),
        ("RISING", False),
        ("FALLING", False),
        ("WEIBULL", True),
        ("NEXT", True),
        ("RISING", True),
        ("FALLING", True),
    ],
)
@pytest.mark.parametrize("p", [1, 2])
def test_a_range_against_the_exact_ceiling(p, law, late):
    """Theorem 2 holds for any numbers: also for a plan that was spoiled, of
    which much is left for the further move to make up."""
    mp = pytest.importorskip("mpmath")
    rng = np.random.default_rng([98, p])
    closed = 0
    with mp.workdps(40):
        for trial in range(32):
            size = 12
            Z = rng.normal(size=(size, p))
            x = 4.0 * rng.weibull(rng.uniform(0.7, 3), size) + 0.05
            rows = _rows(x, Z, rng.uniform(size=size) < 0.7)
            rows = rows._replace(law=getattr(sc, law))
            if late:
                # (some from 0, but for the law of those that all are late)
                some = rng.uniform(size=size) < (1 if law == "NEXT" else 0.7)
                e = x * rng.uniform(0.02, 0.95, size) * some
                rows = rows._replace(e=e)
            if not rows.failed.any():
                continue
            s = np.exp(rng.uniform(-1, 0 if law == "NEXT" else 1.2))
            floor = float(rng.choice([0.0, 1e-3]))
            at = sc.best_at(rows, s, floor)
            q = sc._multipliers(rows, at, s, floor)
            # (large multipliers of H, not those next to 0 of the best)
            on_H = q[1] + 0.05 * rng.uniform(size=size)
            if rows.numbers(1.0)[1] is None:
                on_H = 0.0 * on_H
            width = rng.choice([1e-6, 1e-3, 1e-2, 0.03])
            lo, hi = np.array([s * (1 - width)]), np.array([s * (1 + width)])
            if law == "NEXT" and trial % 3 == 0:
                # (from the limit at a shape of 0 on)
                lo, hi = np.zeros(1), np.array([0.02 * width])
                at = sc.best_at(rows, 0.5 * hi[0], floor)
                q = sc._multipliers(rows, at, 0.5 * hi[0], floor)
            by = sc.plan(
                rows,
                lo,
                hi,
                sc._Set(q[0][None], on_H[None], np.array([floor])),
            )
            kind = trial % 4
            if kind == 1:
                by = by._replace(M=by.M * rng.choice([0.8, 1.2]))
            if kind in (1, 2):
                off = 10.0 ** rng.uniform(-4, -2)
                by = by._replace(
                    moved=by.moved * (1 + off * rng.normal(size=2 * size))
                )
            if kind == 3:
                by = by._replace(turned=0.0 * by.turned)
            top = sc.ceiling_of(rows, lo, hi, by)[0]
            if not np.isfinite(top):
                continue
            closed += 1
            for part in (0.0, 0.3, 1.0):
                there = mp.mpf(lo[0]) + part * (mp.mpf(hi[0]) - mp.mpf(lo[0]))
                true, least = _true_ceiling(mp, rows, by, 0, there)
                assert least[0] > 0 and least[1] >= 0
                assert mp.mpf(float(top)) >= true
    assert closed > 12


def test_a_multiplier_below_0_shows_nothing():
    x, Z, c, n, _ = _data(1)
    rows = _rows(x, Z, c == 0, n)
    s = np.array([1.3])
    q = sc._multipliers(rows, sc.best_at(rows, 1.3), 1.3)
    by = sc.plan(rows, s, s, sc._Set(q[0][None], q[1][None] + 1e-3))
    assert np.isfinite(sc.ceiling_of(rows, s, s, by)[0])
    for place in (x.size + 1, int(np.flatnonzero(c == 0)[0])):
        moved = by.moved.copy()
        moved[0, place] = -1e-4
        assert sc.ceiling_of(rows, s, s, by._replace(moved=moved))[0] == np.inf


def test_next_to_0_where_the_inequality_breaks():
    """Up to a shape at which the first balance does not hold any more,
    nothing may be said."""
    given = refused = 0
    for seed in range(12):
        x, Z, c, n, _ = _data(seed)
        rows = _rows(x, Z, c == 0, n)
        s = 0.3
        q = sc._multipliers(rows, sc.best_at(rows, s), s)
        for end in (0.15, 0.3, 0.45, 0.9, 1.5):
            low = sc.next_to_0(rows, end, q)
            refused += not np.isfinite(low)
            given += np.isfinite(low)
            for part in (1.0, 0.7, 0.4):
                p = sc.best_at(rows, part * end)
                there = sc.log_likelihood(rows, part * end, p[0], p[1:])
                assert there.lo <= low
    assert given > 5 and refused > 5


@pytest.mark.parametrize("wrong", [0.8, 1.2])
def test_next_to_0_makes_its_balances_exact(monkeypatch, wrong):
    """The inverse is only a help: with one that is 20% off the ceiling is
    not below that of the balanced multipliers."""
    for seed in range(8):
        x, Z, c, n, rng = _data(seed)
        rows = _rows(x, Z, c == 0, n)
        q = sc._multipliers(rows, sc.best_at(rows, 0.3), 0.3)
        off = 1 + 0.02 * rng.normal(size=x.size)
        q = q[0] * off, q[1]
        right = sc.next_to_0(rows, 0.1, q)
        with monkeypatch.context() as patch:
            inverse = sc.finite_pinv
            patch.setattr(sc, "finite_pinv", lambda m: wrong * inverse(m))
            assert sc.next_to_0(rows, 0.1, q) >= right - 1e-9


def _far_up_by_hand(rows, S, late, early):
    """Theorem 3's formula in doubles, written out from the page."""
    x, n, k = rows.x, rows.n, late.units[0]
    J = [b for b in early if max(x[b.units]) < x[k]]
    own = {b.units[0] for b in J}
    others = [i for i in np.flatnonzero(rows.failed) if i not in own]
    theta = {i: 0.5 if i in late.units else 1.0 for i in others}
    N = n[rows.failed].sum()
    R = sum(n[b.units[0]] * np.log(x[k] / max(x[b.units])) for b in J)
    if not J or S < max(1.0, N / R):
        return np.inf
    kappa = (
        min(
            n[i] * (0.5 if theta.get(i) == 0.5 else 1.0) * x[i] / float(w)
            for i, w in zip(late.units, late.weights)
        )
        / x[k]
    )
    out = -R * S
    for b in J:
        A = sum(float(v) / x[i] for i, v in zip(b.units, b.weights))
        out += n[b.units[0]] * np.log(A)
    out -= sum(n[i] * np.log(theta[i] * x[i]) for i in others)
    return out + max(0.0, N * np.log(S * N / kappa) - N)


def test_far_up_is_the_formula_of_the_page():
    halves = below = 0
    for seed in range(10):
        x, Z, c, n, _ = _data(seed)
        if seed % 2:
            # (the last unit a failure, whose n H is used twice)
            c = np.where(x == x.max(), 0, c)
        rows = _rows(x, Z, c == 0, n)
        early = sc.early_balances(rows)
        for late in sc.late_balances(rows):
            halves += any(rows.failed[i] for i in late.units)
            for S in (0.9, 1.1, 1.5, 3.0, 8.0, 40.0):
                want = _far_up_by_hand(rows, S, late, early)
                got = sc.far_up(rows, S, late, early)
                below += not np.isfinite(want)
                if not np.isfinite(want):
                    assert got == np.inf
                else:
                    assert want - 1e-9 <= got <= want + 1e-6
    assert halves > 2 and below > 5


def _recorded(monkeypatch, rows, s, level):
    """What :func:`ceiling` closed: ranges and their ceilings, and the ends
    that the shapes next to 0 were settled up to."""
    ranges, ends = [], []
    over, low = sc.over_ranges, sc.next_to_0

    def watched(rows, lo, hi, q):
        out = over(rows, lo, hi, q)
        ranges.extend(zip(lo, hi, out))
        return out

    def watched_low(rows, end, q):
        out = low(rows, end, q)
        ends.append((end, out))
        return out

    monkeypatch.setattr(sc, "over_ranges", watched)
    monkeypatch.setattr(sc, "next_to_0", watched_low)
    return sc.ceiling(rows, s, level), ranges, ends


@pytest.mark.parametrize("seed", range(3))
def test_the_ranges_cover_every_shape(monkeypatch, seed):
    """Those that were closed join each other from the end of theorem 4 to
    the start of theorem 3, and the gap is of the highest of all."""
    x, Z, c, n, _ = _data(seed)
    model = _fit(x, Z, c, n)
    rows, s = sc.rows_of(model), float(model.params[1])
    t = (x.max() / model.params[0]) ** s
    level = float(sc.log_likelihood(rows, s, t, [model.params[2]]).lo)
    found, ranges, ends = _recorded(monkeypatch, rows, s, level)
    assert found.gap is not None
    closed = sorted((a, b, top) for a, b, top in ranges if top <= level + 1e-6)
    end, low = ends[-1]
    assert low <= level
    at = end if rows.law is sc.WEIBULL else 0.0
    for a, b, _ in closed:
        assert a <= at
        at = max(at, b)
    assert at == found.far
    late, early = sc.late_balances(rows), sc.early_balances(rows)
    assert min(sc.far_up(rows, at, one, early) for one in late) <= level
    assert found.gap >= max(top for _, _, top in closed) - level


def test_windows_that_end_are_not_covered():
    x, Z, c, n, _ = _data(0)
    ends = np.full(x.size, np.inf)
    ends[3] = 2.0 * x[3]
    c = np.where(np.arange(x.size) == 3, 0, c)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.WeibullAH.fit(x, Z[:, None], c=c, n=n, tr=ends)
    found = sc.check_shapes(model)
    assert found.gap is None and "``tr``" in found.reason


def test_nothing_is_proven_where_numpy_is_off(monkeypatch):
    x, Z, c, n, _ = _data(0)
    model = _fit(x, Z, c, n)
    assert sc.check_shapes(model).gap is not None
    log = np.log
    monkeypatch.setattr(np, "log", lambda v: log(v) * (1.0 + 1e-13))
    trusted.cache_clear()
    try:
        found = sc.check_shapes(model)
        assert found.gap is None and "numpy" in found.reason
    finally:
        monkeypatch.undo()
        trusted.cache_clear()
    assert trusted()


def _gompertz_far_by_hand(rows, S, late, balances, rises):
    """Theorems 8 and 9 in doubles, written out from the page."""
    x, n, k = rows.x, rows.n, late.units[0]
    a, last = S / rows.x.max(), rows.x.max()
    J = [b for b in balances if not rises or max(x[b.units]) < x[k]]
    own = {b.units[0] for b in J}
    others = [i for i in np.flatnonzero(rows.failed) if i not in own]
    theta = {i: 0.5 if i in late.units else 1.0 for i in others}
    if not J:
        return np.inf
    mine = [
        (
            n[b.units[0]],
            sum(float(v) for v in b.weights),
            x[k] - max(x[b.units]) if rises else min(x[b.units]),
        )
        for b in J
    ]
    R = sum(m * far for m, _, far in mine)
    N = n[rows.failed].sum() if rises else sum(m for m, _, _ in mine)
    if a < N / R:
        return np.inf
    least = min(
        n[i] * (0.5 if theta.get(i) == 0.5 else 1.0) * x[i] / float(w)
        for i, w in zip(late.units, late.weights)
    )
    out = -R * a - sum(n[i] * np.log(theta[i] * x[i]) for i in others)
    if rises:
        out += sum(m * np.log(V / x[k]) for m, V, _ in mine)
        U = a * x[k] / -np.expm1(-a * x[k])
        return out + max(0.0, N * np.log(U * N / (least / x[k])) - N)
    kappa = least * sum(
        float(w) / x[i] * -np.expm1(-a * x[i])
        for i, w in zip(late.units, late.weights)
    )
    out += sum(m * np.log(V / -np.expm1(-a * last)) for m, V, _ in mine)
    return out + N * np.log(a * N / kappa) - N


@pytest.mark.parametrize("rises", [True, False])
def test_the_gompertz_ends_are_the_formulas_of_the_page(rises):
    halves = below = 0
    for seed in range(10):
        x, Z, c, n, _ = _data(seed)
        if seed % 2:
            c = np.where(x == x.max(), 0, c)
        rows = _rows(x, Z, c == 0, n)
        rows = rows._replace(law=sc.RISING if rises else sc.FALLING)
        balances = sc.early_balances(rows, last=rises)
        end = sc.gompertz_up if rises else sc.gompertz_down
        for late in sc.late_balances(rows):
            halves += any(rows.failed[i] for i in late.units)
            for S in (0.2, 1.0, 2.0, 5.0, 20.0, 80.0):
                want = _gompertz_far_by_hand(rows, S, late, balances, rises)
                got = end(rows, S, late, balances)
                below += not np.isfinite(want)
                if not np.isfinite(want):
                    assert got == np.inf
                else:
                    assert want - 1e-9 <= got <= want + 1e-6
    assert halves > 2 and below > 2


def test_the_first_balance_is_late():
    """Of a falling hazard's balances the first age is as late as it can be,
    of a rising one's the last age as early."""
    rows = _rows([1.0, 2.0, 3.0, 4.0], [1.0, 1.0, -1.0, 1.0], np.ones(4))
    early = {b.units[0]: b.units for b in sc.early_balances(rows)}
    late = {b.units[0]: b.units for b in sc.early_balances(rows, last=False)}
    assert set(early[2]) == {2, 0} or set(early[2]) == {2, 1}
    assert set(late[2]) == {2, 3} and set(late[3]) == {3, 2}


@pytest.mark.parametrize("seed", [1, 3])
def test_the_ranges_cover_both_half_lines(monkeypatch, seed):
    model, _ = _gompertz(seed)
    seen, over = {}, sc.over_ranges

    def watched(rows, lo, hi, q):
        out = over(rows, lo, hi, q)
        seen.setdefault(id(rows.law), []).extend(zip(lo, hi, out))
        return out

    monkeypatch.setattr(sc, "over_ranges", watched)
    found = sc.check_shapes(model)
    assert found.gap is not None
    level = -model.neg_ll()
    rows, highest = sc.rows_of(model), -np.inf
    s = model.params[0] * rows.x.max()
    for one in sc._gompertz_ends(rows, s, level):
        at = 0.0
        for a, b, top in sorted(seen[id(one.rows.law)]):
            if top <= level + 1e-6:
                assert a <= at
                at, highest = max(at, b), max(highest, top)
        assert at == pytest.approx(one.grid[-1], rel=1e-9)
        highest = max(highest, one.top)
    assert found.gap >= highest - level - 1e-9


def test_a_better_answer_next_to_a_shape_of_0():
    """Asked of a shape far above the best one: the shapes next to 0 are not
    settled before their ceiling is below the fit."""
    rng = np.random.default_rng(100)
    x = 5.0 * rng.weibull(0.2, 50) + 1e-3
    Z = 2.0 * rng.integers(0, 2, 50) - 1
    rows = _rows(x, Z, np.ones(50))
    p = sc.best_at(rows, 2.0)
    level = float(sc.log_likelihood(rows, 2.0, p[0], p[1:]).lo)
    p = sc.best_at(rows, 0.2)
    assert sc.log_likelihood(rows, 0.2, p[0], p[1:]).lo > level + 1
    (ends,) = sc._weibull_ends(rows, 2.0, level)
    assert ends.top <= level and ends.grid[0] < 0.2
    found = sc.ceiling(rows, 2.0, level)
    assert found.gap is None and found.reason == "higher"


# -- late entry ---------------------------------------------------------------


def _late(seed, some=True):
    """Lives of which each, or each but some, was watched from later on."""
    rng = np.random.default_rng([102, seed])
    n = int(rng.integers(12, 60))
    Z = rng.integers(0, 2, n) * 2.0 - 1 if seed % 2 else rng.normal(size=n)
    x = np.minimum(
        5 * rng.weibull(rng.uniform(0.6, 4), n),
        rng.exponential(size=n) / (0.01 + 0.1 * np.abs(Z)),
    )
    x = x + 0.02
    cut = np.quantile(x, rng.uniform(0.6, 1))
    c, x = (x > cut).astype(int), np.minimum(x, cut)
    e = x * rng.uniform(0.02, 0.95, n)
    if some:
        e = e * (rng.random(n) < 0.6)
    return x, e, c, Z, rng


def _late_fit(kind, x, e, c, Z, w=None):
    fitter = sp.WeibullAH
    if kind == "Gompertz":
        fitter = regression.AdditiveHazardsFitter.create(sp.Gompertz)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitter.fit(
            x,
            np.reshape(Z, (len(x), -1)),
            c=c,
            w=w,
            tl=np.where(np.asarray(e) > 0, e, -np.inf),
        )


def _own_scale(rows, s, t):
    """The package's parameters of the baseline, from a law's ``(s, t)``."""
    last = rows.x.max()
    if rows.law in (sc.WEIBULL, sc.NEXT):
        t = t if rows.law is sc.WEIBULL else t / s
        return last * t ** (-1 / s), s
    if rows.law is sc.RISING:
        return s / last, t * s / last / np.expm1(s)
    t = t * np.exp(s * rows.e.min() / last)
    return -s / last, t * s / last / -np.expm1(-s)


@pytest.mark.parametrize("some", [True, False])
@pytest.mark.parametrize("kind", ["Weibull", "Gompertz"])
@pytest.mark.parametrize("seed", range(3))
def test_a_fit_with_late_entry(kind, some, seed):
    """Proven; nothing tried is above it; and a member's value is the one
    that the package gives it."""
    x, e, c, Z, rng = _late(seed, some)
    model = _late_fit(kind, x, e, c, Z)
    found = sc.check_shapes(model)
    assert found.gap is not None and found.gap <= 1e-6
    rows, level = sc.rows_of(model), -model.neg_ll()
    assert np.all(rows.e > 0) != some
    laws = [sc.WEIBULL] if kind == "Weibull" else [sc.RISING, sc.FALLING]
    if laws == [sc.WEIBULL] and not some:
        laws.append(sc.NEXT)
    tried = 0
    for law in laws:
        mine = rows._replace(law=law)
        for _ in range(15):
            s = np.exp(rng.uniform(-3, 0 if law is sc.NEXT else 1.5))
            at = sc.best_at(mine, s)
            if at is None:
                continue
            value = sc.log_likelihood(mine, s, at[0], at[1:])
            assert value.lo <= level + found.gap + 1e-9
            if np.isfinite(value.lo):
                tried += 1
                own = -float(
                    model.model.neg_ll(
                        model.data, *_own_scale(mine, s, at[0]), *at[1:]
                    )
                )
                assert own == pytest.approx(value.lo, rel=1e-8, abs=1e-8)
    assert tried > 10


def _far_with_entries(rows, S, held, balances, kind):
    """Theorems 12 and 13 in doubles, written out from the page."""
    x, e, n, k = rows.x, rows.e, rows.n, held.units[0]
    D, last = x - e, x.max()
    a = S if kind == "Weibull" else S / last
    j = min(held.units, key=lambda i: e[i])
    if kind == "falling":
        J = [b for b in balances if min(x[b.units]) > e[j]]
    else:
        J = [b for b in balances if max(x[b.units]) < x[k]]
    if not J:
        return np.inf
    own = {b.units[0] for b in J}
    others = [i for i in np.flatnonzero(rows.failed) if i not in own]
    theta = {i: 0.5 if i in held.units else 1.0 for i in others}
    least = min(
        n[i] * (0.5 if theta.get(i) == 0.5 else 1.0) * D[i] / float(w)
        for i, w in zip(held.units, held.weights)
    )
    N = n[rows.failed].sum()
    out = -sum(n[i] * np.log(theta[i] * D[i]) for i in others)
    R = 0.0
    for b in J:
        m = n[b.units[0]]
        if kind == "Weibull":
            R += m * np.log(x[k] / max(x[b.units]))
            A = sum(float(v) / x[i] for i, v in zip(b.units, b.weights))
        else:
            V = sum(float(v) for v in b.weights)
            A = V if kind == "falling" else V / x[k]
            R += m * (
                min(x[b.units]) - e[j]
                if kind == "falling"
                else x[k] - max(x[b.units])
            )
        out += m * np.log(A)
    if kind == "falling":
        N = sum(n[i] for i in own)
        w = float(held.weights[held.units.index(j)])
        kappa = w / D[j] * -np.expm1(-a * D[j]) * least
        if a < N / R:
            return np.inf
        return out - R * a + N * np.log(a * N / kappa) - N
    if a < N / R or (kind == "Weibull" and a < 1):
        return np.inf
    if kind == "Weibull":
        kappa, U = least / D[k] * (1 - (e[k] / x[k]) ** a), a
    else:
        kappa = least / D[k] * (-np.expm1(-a * D[k]) if e[k] > 0 else 1.0)
        U = a * x[k] / -np.expm1(-a * x[k])
    return out - R * a + max(0.0, N * np.log(U * N / kappa) - N)


@pytest.mark.parametrize("kind", ["Weibull", "rising", "falling"])
def test_the_ends_with_entries_are_the_formulas_of_the_page(kind):
    law, end = {
        "Weibull": (sc.WEIBULL, sc.far_up),
        "rising": (sc.RISING, sc.gompertz_up),
        "falling": (sc.FALLING, sc.late_down),
    }[kind]
    closed = halves = below = entered = 0
    for seed in range(12):
        x, e, c, Z, _ = _late(seed, seed % 3 > 0)
        if seed % 2:
            c = np.where(x == x.max(), 0, c)
        rows = _rows(x, Z, c == 0)._replace(law=law, e=e)
        balances = sc.early_balances(rows, last=kind != "falling")
        held = sc.late_balances(rows)
        for one in held + (balances[:3] if kind == "falling" else []):
            halves += any(rows.failed[i] for i in one.units)
            entered += e[one.units[0]] > 0
            for S in (0.3, 1.0, 1.7, 4.0, 15.0, 60.0):
                want = _far_with_entries(rows, S, one, balances, kind)
                got = end(rows, S, one, balances)
                below += not np.isfinite(want)
                closed += np.isfinite(want)
                if np.isfinite(want):
                    assert want - 1e-9 <= got <= want + 1e-6
                else:
                    assert got == np.inf
    assert min(closed, halves, below, entered) > 2


def _example(entry):
    """The page's: two failures at 1, and two units watched from 1 to 10."""
    rows = _rows([1.0, 1, 10, 10], [0.0, 0, 1, -1], [1, 1, 0, 0])
    return rows._replace(e=np.array([entry, entry, 1.0, 1.0]))


def test_a_likelihood_whose_best_is_at_a_shape_of_0():
    """No Weibull reaches the limit there: a fit further up is told that
    something is higher, whatever its shape."""
    rows = _example(0.5)
    limit = rows._replace(law=sc.NEXT)
    at = sc.best_at(limit, 0.0)
    best = sc.log_likelihood(limit, 0.0, at[0], at[1:]).lo
    want = 2 * np.log(2 / (2 * np.log(2) + 2 * np.log(10))) - 2
    assert best == pytest.approx(want, abs=1e-6)
    before = best
    for s in (1e-4, 0.01, 0.1, 0.5):
        at = sc.best_at(limit, s)
        value = float(sc.log_likelihood(limit, s, at[0], at[1:]).lo)
        assert value < before
        before = value
        found = sc.ceiling(rows, s, value)
        assert found.gap is None and found.reason == "higher"
        assert found.shape < s


def test_a_likelihood_whose_best_shape_is_next_to_0():
    """With the entry at 0.01 some members are above the limit."""
    rows = _example(0.01)
    shapes = np.linspace(0.2, 0.45, 26)
    limit = rows._replace(law=sc.NEXT)

    def value(s):
        at = sc.best_at(limit, s)
        return float(sc.log_likelihood(limit, s, at[0], at[1:]).lo)

    best = max(shapes, key=value)
    for _ in range(40):
        step = 0.01 * 0.6**_
        best = max((best - step, best, best + step), key=value)
    assert value(best) > value(0.0) + 0.3
    found = sc.ceiling(rows, best, value(best))
    assert found.gap is not None and found.gap <= 1e-6


@pytest.mark.parametrize("seed", [0, 2])
def test_the_two_laws_of_a_weibull_join(monkeypatch, seed):
    """Where all entered late: every shape from 0 to 1 in one, from 1 to the
    far end in the other."""
    x, e, c, Z, _ = _late(seed, False)
    model = _late_fit("Weibull", x, e, c, Z)
    seen, over = {}, sc.over_ranges

    def watched(rows, lo, hi, q):
        out = over(rows, lo, hi, q)
        seen.setdefault(id(rows.law), []).extend(zip(lo, hi, out))
        return out

    monkeypatch.setattr(sc, "over_ranges", watched)
    found = sc.check_shapes(model)
    assert found.gap is not None
    level = -model.neg_ll()
    for law, start, end in ((sc.NEXT, 0, 1), (sc.WEIBULL, 1, found.far)):
        at = start
        for a, b, top in sorted(seen[id(law)]):
            if top <= level + 1e-6:
                assert a <= at
                at = max(at, b)
        assert at == end


def test_a_fit_that_is_not_the_best_with_late_entry():
    """Two peaks: the search stops at the one on the edge."""
    x = [3.66, 3.66, 3.59, 3.56, 1.4, 1.88, 2.76, 3.66, 2.61, 3.66, 3.66]
    x += [2.86, 1.59]
    e = [2.45, 0.0069, 1.33, 0.444, 0.293, 1.23, 0.387, 2.24, 1.8, 0.76]
    e += [2.79, 1.74, 0.758]
    Z = [0.0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0]
    c = [1, 1, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0]
    rows = _rows(x, Z, np.array(c) == 0)._replace(e=np.array(e))
    at = sc.best_at(rows, 2.2)
    lower = float(sc.log_likelihood(rows, 2.2, at[0], at[1:]).lo)
    found = sc.ceiling(rows, 2.2, lower)
    assert found.gap is None and found.reason == "higher"


@pytest.mark.parametrize("law", ["WEIBULL", "NEXT", "RISING", "FALLING"])
def test_a_floor_is_added_to_the_limits_and_not_to_the_loss(law):
    """A loss that is too large would put the ceiling too low."""
    law = getattr(sc, law)
    x, e = np.array([2.0, 5.0, 7.0, 9.0]), np.array([0.5, 1.0, 3.0, 4.0])
    y, floor = law.late_ages(x, e), 0.01
    for s in (0.2, 0.9):
        without = law.late_parts(x, e, y, Iv(s), None)
        with_it = law.late_parts(x, e, y, Iv(s), floor)
        exact = law.late_numbers(x, e, s, floor)
        for k, was in enumerate(law.late_numbers(x, e, s, 0.0)):
            if was is None:
                assert without[k] is None and with_it[k] is None
                continue
            np.testing.assert_allclose(without[k].lo, was, rtol=1e-12)
            np.testing.assert_allclose(without[k].hi, was, rtol=1e-12)
            np.testing.assert_allclose(with_it[k].lo, exact[k], rtol=1e-12)
            np.testing.assert_allclose(with_it[k].hi, exact[k], rtol=1e-12)
            assert np.all(exact[k] == was if k == 2 else exact[k] > was)
