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


# -- each step against its own exact value ------------------------------------


def _true_ceiling(mp, rows, by, i, s):
    """``K`` of the multipliers that the ``i``-th plan stands for at the
    shape ``s``, with the balances solved for in 40 digits, and the least of
    them (those of the failures, and all)."""
    size, d = rows.x.size, rows.Z.shape[1] + 1
    x = [mp.mpf(float(v)) for v in rows.x]
    n = [mp.mpf(float(v)) for v in rows.n]
    Z = [[mp.mpf(float(v)) for v in row] for row in rows.Z]
    floor = mp.mpf(float(np.broadcast_to(by.floor, (len(by.c), 1))[i, 0]))
    e = [mp.exp(s * mp.log(v / max(x))) for v in x]
    G = mp.matrix(d, 2 * size)
    for u in range(size):
        G[0, u], G[0, size + u] = s * (e[u] + floor) / x[u], e[u] + floor
        for j in range(1, d):
            G[j, u], G[j, size + u] = Z[u][j - 1], x[u] * Z[u][j - 1]
    ds = s - mp.mpf(float(by.c[i]))
    w = mp.matrix(
        [
            mp.mpf(float(a)) + ds * mp.mpf(float(b))
            for a, b in zip(by.moved[i], by.turned[i])
        ]
    )
    g = mp.matrix(
        [sum(a * b for a, b in zip(n, e))]
        + [
            sum(n[u] * x[u] * Z[u][j] for u in range(size))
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


@pytest.mark.parametrize("p", [1, 2])
def test_a_range_against_the_exact_ceiling(p):
    """Theorem 2 holds for any numbers: also for a plan that was spoiled, of
    which much is left for the further move to make up."""
    mp = pytest.importorskip("mpmath")
    rng = np.random.default_rng([98, p])
    closed = 0
    with mp.workdps(40):
        for trial in range(60):
            size = 12
            Z = rng.normal(size=(size, p))
            x = 4.0 * rng.weibull(rng.uniform(0.7, 3), size) + 0.05
            rows = _rows(x, Z, rng.uniform(size=size) < 0.7)
            if not rows.failed.any():
                continue
            s = np.exp(rng.uniform(-1, 1.2))
            floor = float(rng.choice([0.0, 1e-3]))
            at = sc.best_at(rows, s, floor)
            q = sc._multipliers(rows, at, s, floor)
            # (large multipliers of H, not those next to 0 of the best)
            on_H = q[1] + 0.05 * rng.uniform(size=size)
            width = rng.choice([1e-6, 1e-3, 1e-2, 0.03])
            lo, hi = np.array([s * (1 - width)]), np.array([s * (1 + width)])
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
    assert closed > 25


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
    for seed in range(20):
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
    assert given > 10 and refused > 10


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
    for seed in range(24):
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
    assert halves > 5 and below > 20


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


@pytest.mark.parametrize("seed", range(6))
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
    at = end
    for a, b, _ in closed:
        assert a <= at
        at = max(at, b)
    assert at == found.far
    late, early = sc.late_balances(rows), sc.early_balances(rows)
    assert min(sc.far_up(rows, at, one, early) for one in late) <= level
    assert found.gap >= max(top for _, _, top in closed) - level


@pytest.mark.parametrize("window", ["tl", "tr"])
def test_late_entries_and_windows_are_not_covered(window):
    x, Z, c, n, _ = _data(0)
    ends = np.full(x.size, -np.inf if window == "tl" else np.inf)
    ends[3] = 0.5 * x[3] if window == "tl" else 2.0 * x[3]
    c = np.where(np.arange(x.size) == 3, 0, c)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.WeibullAH.fit(x, Z[:, None], c=c, n=n, **{window: ends})
    found = sc.check_shapes(model)
    assert found.gap is None and "windows" in found.reason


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
