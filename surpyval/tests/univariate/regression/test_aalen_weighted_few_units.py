"""The bounds of a weighted ``AalenAdditive`` where few units are at risk
(#2504; ``docs/proofs/aalen_weights.rst``). The numbers that the fits are held
to are worked out in this file, in fractions, from the page's formulas."""

from fractions import Fraction

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import surpyval as sp
from surpyval.univariate.regression.additive_hazards import aalen_additive

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

# -- the page's formulas, in fractions ---------------------------------------


def _solve(A, b):
    """``A^-1 b``, or None where ``A`` is singular."""
    q = len(A)
    rows = [list(A[i]) + [b[i]] for i in range(q)]
    for i in range(q):
        pivot = next((k for k in range(i, q) if rows[k][i] != 0), None)
        if pivot is None:
            return None
        rows[i], rows[pivot] = rows[pivot], rows[i]
        rows[i] = [v / rows[i][i] for v in rows[i]]
        for k in range(q):
            if k != i:
                rows[k] = [
                    a - rows[k][i] * c for a, c in zip(rows[k], rows[i])
                ]
    return [row[-1] for row in rows]


def _dot(a, b):
    return sum((p * q for p, q in zip(a, b)), Fraction(0))


def _worked_out(x, Z, w, c=None, tl=None, together=(), limit=Fraction(1, 2)):
    """``(times, B, V)``: every unit in a row of its own. The rows of
    ``together`` are set aside as units that fail with no survivor to tell of
    their covariates."""
    x = [Fraction(float(v)) for v in x]
    w = [Fraction(float(v)) for v in w]
    X = [
        [Fraction(1), *(Fraction(float(v)) for v in np.atleast_1d(z))]
        for z in Z
    ]
    c = [0] * len(x) if c is None else c
    tl = (
        [Fraction(0)] * len(x)
        if tl is None
        else [Fraction(float(v)) for v in tl]
    )
    q = len(X[0])
    psi = [[Fraction(0)] * q for _ in x]
    counts = [[Fraction(0)] * q for _ in range(q)]
    B, times, Bs, Vs = [Fraction(0)] * q, [], [], []
    for t in sorted({a for a, flag in zip(x, c) if flag == 0}):
        risk = [i for i in range(len(x)) if tl[i] < t <= x[i]]
        A = [
            [sum(w[i] * X[i][a] * X[i][b] for i in risk) for b in range(q)]
            for a in range(q)
        ]
        g = {i: _solve(A, [w[i] * v for v in X[i]]) for i in risk}
        if any(v is None for v in g.values()):
            break
        failed = [i for i in risk if x[i] == t and c[i] == 0]
        aside = [
            i for i in failed if _dot(X[i], g[i]) > limit or i in together
        ]
        left = [i for i in failed if i not in aside]
        B = [b + sum(g[i][a] for i in failed) for a, b in enumerate(B)]
        dB = [sum((g[i][a] for i in left), Fraction(0)) for a in range(q)]
        for i in risk:
            e = (i in left) - _dot(X[i], dB)
            psi[i] = [p + v * e for p, v in zip(psi[i], g[i])]
        for i in aside:
            for a in range(q):
                for b in range(q):
                    counts[a][b] += g[i][a] * g[i][b]
        times.append(float(t))
        Bs.append([float(b) for b in B])
        Vs.append(
            [
                [
                    float(counts[a][b] + sum(p[a] * p[b] for p in psi))
                    for b in range(q)
                ]
                for a in range(q)
            ]
        )
    return np.array(times), np.array(Bs), np.array(Vs)


def _held_to(x, Z, w, **options):
    """The fit and its numbers, held to those worked out."""
    together = options.pop("together", ())
    model = sp.AalenAdditive.fit(x, Z, w=w, **options)
    times, B, V = _worked_out(x, Z, w, together=together, **options)
    assert_array_equal(model.x, times)
    # (a covariate is measured from its mean in the fit: 0 is 0 to rounding)
    assert_allclose(model.B, B, rtol=1e-11, atol=1e-13)
    assert_allclose(model._B_cov, V, rtol=1e-11, atol=1e-13)
    return model


def _by_residuals(monkeypatch, *args, **options):
    """The variance before #2504."""
    with monkeypatch.context() as patch:
        patch.setattr(aalen_additive, "_OWN_SAY", np.inf)
        return sp.AalenAdditive.fit(*args, **options)


# -- the example of the issue ------------------------------------------------


def test_a_unit_alone_at_its_covariates():
    x, Z, w = [12, 20, 33], [[0], [1], [0]], [1, 2, 1.5]
    model = _held_to(x, Z, w)
    # By hand: at 12 the units with Z = 0 weigh 1 and 1.5, and the first
    # fails: psi is +-0.24. At 20 the only one with Z = 1 fails, and its
    # hazard of 1 has the variance 1
    assert_allclose(model.B[-1], [0.4, 0.6], rtol=1e-14)
    var = 2 * 0.24**2
    assert_allclose(model._B_cov[-1], [[var, -var], [-var, 1 + var]])
    lower, upper = model.cb([20.0], Z=[1])[0]
    assert lower < 0.01 and upper == 1.0
    # and it says nothing of the others
    after, before = model.cb([20.0, 12.0], Z=[0])
    assert_allclose(after, before, rtol=1e-12)


def test_the_second_example_of_the_issue():
    x = [12, 20, 33, 41, 18, 25, 9, 50]
    Z = [[0], [1], [0], [1], [1], [0], [1], [0]]
    w = [1, 2, 1.5, 1, 3, 0.5, 2, 1]
    model = _held_to(x, Z, w)
    lower, upper = model.cb([41.0], Z=[1])[0]
    assert lower < 0.01 and upper > 0.9


# -- both sides of the limit -------------------------------------------------


@pytest.mark.parametrize("weight, aside", [(1.0, False), (1.001, True)])
def test_by_a_hair(weight, aside, monkeypatch):
    """Two units with ``Z = 1``: that of a weight of 1.001 has 0.50025 of
    the say in the hazard of the two."""
    x, Z = [5, 10, 20, 30, 40], [[0], [1], [1], [0], [0]]
    w = [1, weight, 1, 1, 1]
    model = _held_to(x, Z, w)
    before = _by_residuals(monkeypatch, x, Z, w=w)
    assert_array_equal(model.B, before.B)
    assert_array_equal(model._B_cov[0], before._B_cov[0])
    # (that of half the say has half of its variance by its residuals)
    share = before._B_cov[1, 1, 1] / model._B_cov[1, 1, 1]
    assert (share < 0.75) == aside and (share == 1.0) == (not aside)


def test_a_great_weight_among_few(monkeypatch):
    """No rank falls when the unit of the weight 100 fails, and hardly any
    of the variance was left."""
    x, Z = [10, 20, 30, 40], [[1], [1], [0], [0]]
    w = [100, 1, 1, 1]
    model = _held_to(x, Z, w)
    before = _by_residuals(monkeypatch, x, Z, w=w)
    share = before._B_cov[0, 1, 1] / model._B_cov[0, 1, 1]
    assert share == pytest.approx(2 / 101**2, rel=1e-10)
    # The light one keeps its residuals
    light = _held_to(x, Z, [1, 100, 1, 1])
    before = _by_residuals(monkeypatch, x, Z, w=[1, 100, 1, 1])
    assert_array_equal(light._B_cov[0], before._B_cov[0])


def test_enough_units_change_nothing(monkeypatch):
    """Up to the first failure that is set aside, to the last bit."""
    rng = np.random.default_rng(2504)
    Z = np.repeat([[0.0], [1.0]], 30, axis=0)
    x = rng.exponential(1.0, 60)
    w = rng.uniform(0.5, 2.0, 60)
    after = sp.AalenAdditive.fit(x, Z, w=w)
    before = _by_residuals(monkeypatch, x, Z, w=w)
    assert_array_equal(after.B, before.B)
    same = np.all(after._B_cov == before._B_cov, axis=(1, 2))
    first = int(np.argmin(same))
    assert first > 40 and not np.any(same[first:])
    # the unit that fails there has more than half of the weight of its level
    at = np.flatnonzero(x == after.x[first])[0]
    level = (Z[:, 0] == Z[at, 0]) & (x >= x[at])
    assert w[at] > 0.5 * w[level].sum()


# -- ties, counts, late entry, a number as a covariate -----------------------


def test_units_that_fail_together_with_nobody_left_to_tell():
    x, Z = [10, 10, 20, 30], [[1], [1], [0], [0]]
    w = [1.0, 1.0, 2.0, 1.0]
    model = _held_to(x, Z, w, together=(0, 1))
    # each has half of the hazard of 1
    assert model._B_cov[0, 1, 1] == pytest.approx(0.5, rel=1e-12)
    # a survivor at their covariates tells of them, and they stay
    _held_to([10, 10, 20, 30, 40], [[1], [1], [1], [0], [0]], [1.0] * 5)


def test_a_failure_that_is_set_aside_beside_one_that_is_not():
    """Two failures at 10: the last with ``Z = 1``, and one of four."""
    x = [10, 10, 20, 30, 40]
    _held_to(x, [[1], [0], [0], [0], [0]], [2.0, 1.0, 1.5, 1.0, 3.0])


def test_a_count_is_so_many_units():
    x, Z = [10, 20, 30], [[1], [0], [0]]
    counted = sp.AalenAdditive.fit(x, Z, n=[2, 1, 3], w=[1.5, 1.0, 2.0])
    rows = [0, 0, 1, 2, 2, 2]
    written = _held_to(
        np.array(x)[rows].tolist(),
        np.array(Z)[rows].tolist(),
        [1.5, 1.5, 1.0, 2.0, 2.0, 2.0],
        together=(0, 1),
    )
    assert_allclose(counted._B_cov, written._B_cov, rtol=1e-12)


def test_late_entry_and_censoring():
    x, tl = [10, 20, 30, 40, 50, 60], [0, 5, 0, 15, 25, 0]
    Z, w = [[1], [0], [1], [0], [1], [0]], [1.0, 2.0, 1.5, 0.5, 3.0, 1.0]
    _held_to(x, Z, w, tl=tl)
    _held_to(x, Z, w, tl=tl, c=[0, 1, 0, 0, 0, 1])


@pytest.mark.parametrize("seed", range(6))
def test_two_covariates_that_are_numbers(seed):
    rng = np.random.default_rng([2504, seed])
    n = 12
    x = (rng.permutation(n) + 1).tolist()
    Z = np.round(rng.normal(size=(n, 2)) * 4) / 4
    w = (np.round(np.exp(rng.normal(size=n)) * 8) / 8 + 0.125).tolist()
    _held_to(x, Z.tolist(), w, c=(rng.random(n) < 0.3).astype(int).tolist())


# -- what does not matter ----------------------------------------------------


@pytest.mark.parametrize("scale", [1e-6, 3.0, 1e6])
def test_the_scale_of_the_weights(scale):
    x = [12, 20, 33, 41, 18, 25, 9, 50]
    Z = [[0], [1], [0], [1], [1], [0], [1], [0]]
    w = np.array([1, 2, 1.5, 1, 3, 0.5, 2, 1])
    one = sp.AalenAdditive.fit(x, Z, w=w)
    other = sp.AalenAdditive.fit(x, Z, w=scale * w)
    assert_allclose(other._B_cov, one._B_cov, rtol=1e-11, atol=1e-15)


def test_the_unit_and_the_origin_of_a_covariate():
    x = [12, 20, 33, 41, 18, 25, 9, 50]
    z = np.array([0.0, 1, 0, 1, 1, 0, 1, 0])
    w = [1, 2, 1.5, 1, 3, 0.5, 2, 1]
    one = sp.AalenAdditive.fit(x, z[:, None], w=w)
    other = sp.AalenAdditive.fit(x, 1000.0 + 0.01 * z[:, None], w=w)
    query = [9.0, 20.0, 41.0]
    assert_allclose(
        other.cb(query, Z=[1000.01]), one.cb(query, Z=[1.0]), rtol=1e-9
    )


def test_with_a_ridge_penalty_no_variance_is_lost():
    """The penalty takes a little of the say of a unit alone."""
    x, Z, w = [12, 20, 33], [[0], [1], [0]], [1, 2, 1.5]
    free = sp.AalenAdditive.fit(x, Z, w=w)
    held = sp.AalenAdditive.fit(x, Z, w=w, penalizer=1e-6)
    assert_allclose(held._B_cov[:2], free._B_cov, rtol=1e-4)


def test_without_weights_nothing_changes(monkeypatch):
    x, Z = [12, 20, 33], [[0], [1], [0]]
    after = sp.AalenAdditive.fit(x, Z)
    before = _by_residuals(monkeypatch, x, Z)
    assert_array_equal(after._B_cov, before._B_cov)
    # and at a failure alone, a weighted one grows as this does
    assert_allclose(np.diff(after._B_cov[:, 1, 1]), [1.0], rtol=1e-12)
