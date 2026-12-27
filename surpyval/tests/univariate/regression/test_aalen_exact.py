"""Aalen's additive estimator with late entries, against the estimator
written out in exact fractions.

At each event time ``t`` the increment is ``(X'WX)^-1 X'W dN`` over the
units at risk, ``tl < t <= x``, with ``X`` a column of ones and the
covariates, and the estimate stops before the first event time at which
``X'WX`` has no inverse. In fractions there is no doubt when that is. The
package took the sums over the units at risk as a difference that left
rounding, and an inverse of it: with one unit at risk at the first event
13% to 64% of the fits (6 to 20 units) gave coefficients there and after.
"""

import warnings
from fractions import Fraction

import numpy as np
import pytest
from numpy.testing import assert_allclose

from surpyval import AalenAdditive


def _solved(A, b):
    """``A^-1 b`` in fractions, by elimination; ``None`` without one."""
    q = len(b)
    rows = [list(row) + [v] for row, v in zip(A, b)]
    for k in range(q):
        pivot = next((i for i in range(k, q) if rows[i][k] != 0), None)
        if pivot is None:
            return None
        rows[k], rows[pivot] = rows[pivot], rows[k]
        rows[k] = [v / rows[k][k] for v in rows[k]]
        for i in range(q):
            if i != k:
                f = rows[i][k]
                rows[i] = [v - f * u for v, u in zip(rows[i], rows[k])]
    return [row[-1] for row in rows]


def exact_fit(x, c, tl, Z, w):
    """The event times estimated and the cumulative coefficients there, in
    fractions."""
    x, tl = ([Fraction(float(v)) for v in each] for each in (x, tl))
    w = [Fraction(float(v)) for v in w]
    X = [[Fraction(1)] + [Fraction(float(v)) for v in row] for row in Z]
    q, units = len(X[0]), range(len(x))
    total, times, out = [Fraction(0)] * q, [], []
    for t in sorted({x[i] for i in units if c[i] == 0}):
        at_risk = [i for i in units if tl[i] < t <= x[i]]
        A = [
            [sum(w[i] * X[i][a] * X[i][b] for i in at_risk) for b in range(q)]
            for a in range(q)
        ]
        failed = [i for i in at_risk if x[i] == t and c[i] == 0]
        step = _solved(
            A, [sum(w[i] * X[i][a] for i in failed) for a in range(q)]
        )
        if step is None:
            break
        total = [a + b for a, b in zip(total, step)]
        times.append(float(t))
        out.append(total)
    return times, out


def _exact(x, c, tl, Z, w):
    """:func:`exact_fit` in floats."""
    times, out = exact_fit(x, c, tl, Z, w)
    B = [[float(v) for v in row] for row in out]
    return times, np.reshape(B, (len(times), np.shape(Z)[1] + 1))


def _late_entries(seed):
    r = np.random.default_rng([2026, seed])
    n, p = int(r.integers(6, 30)), int(r.integers(1, 3))
    Z = np.where(
        r.random(p) < 0.5,
        np.round(r.normal(size=(n, p)), 2),
        r.integers(0, 2, (n, p)),
    )
    tl = np.where(r.random(n) < 0.8, np.round(r.uniform(0, 3, n), 1), 0.0)
    x = np.round(tl + r.exponential(1.5, n) + 0.1, 1)
    c = (r.random(n) < 0.3).astype(int)
    c[np.argmin(x)] = 0
    return x, c, tl, Z, r


@pytest.mark.filterwarnings(
    "ignore:.*stopped at", "ignore:.*effective sample size"
)
@pytest.mark.parametrize("weighted", [False, True])
def test_the_estimate_is_the_one_in_fractions(weighted):
    stopped = 0
    for seed in range(120):
        x, c, tl, Z, r = _late_entries(seed)
        if np.linalg.matrix_rank(np.c_[np.ones(len(x)), Z]) < Z.shape[1] + 1:
            continue
        w = np.round(r.uniform(0.5, 2, len(x)), 2) if weighted else None
        times, B = _exact(x, c, tl, Z, np.ones(len(x)) if w is None else w)
        model = AalenAdditive.fit(x, Z, c=c, tl=tl, w=w)
        assert model.B.shape == B.shape
        assert_allclose(model.x, times)
        assert_allclose(model.B, B, rtol=1e-8, atol=1e-10)
        stopped += len(times) == 0
    assert stopped >= 5


def test_nothing_to_estimate_at_the_first_event_is_said():
    """The first failure, at 0.2, has nobody beside it, and a baseline and
    a slope cannot both be had of one unit. The fit gave (0.995, -0.039)
    there, and (1.192, -0.565) two events on."""
    x = np.array([4.6, 2.5, 2.8, 4.1, 0.2, 5.0])
    entry = np.array([2.8, 0.2, 0.8, 2.1, 0.0, 0.4])
    Z = np.array([[1.93], [-1.65], [-0.69], [-1.21], [-0.1], [0.32]])
    with pytest.warns(UserWarning, match="give tl = max") as said:
        model = AalenAdditive.fit(x, Z, tl=entry)
    assert len(said) == 1 and "the 1 units at risk cannot" in str(
        said[0].message
    )
    assert model.stopped_at == 0 and model.B.shape == (0, 2)
    assert np.all(np.isnan(model.sf([1.0, 4.0], [0.5])))
    # What the warning advises: the curves from 1 on, where three units are
    # at risk, stop only where one is left
    kept = x > 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        later = AalenAdditive.fit(
            x[kept], Z[kept], tl=np.maximum(entry, 1)[kept]
        )
    times, B = _exact(
        x[kept], np.zeros(5), np.maximum(entry, 1)[kept], Z[kept], np.ones(5)
    )
    assert len(times) >= 3
    assert_allclose(later.B, B, rtol=1e-10)
