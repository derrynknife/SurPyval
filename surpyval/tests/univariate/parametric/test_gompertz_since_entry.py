"""A Gompertz's log-likelihood on units that entered late, where the cumulative
hazard at the entry is so large that the difference of two of them is lost
(#2361), against the formula with 60 digits."""

import numpy as np
import pytest
from autograd import grad

import surpyval as sp
from surpyval.utils.no_maximum import NoFiniteMaximumError

mpmath = pytest.importorskip("mpmath")
exp, expm1, log, inf = mpmath.exp, mpmath.expm1, mpmath.log, mpmath.inf
mp, mpf = mpmath.mp, mpmath.mpf

#: Seen, still running, found failed and in a range, with and without the
#: window of each closing, and two units that did not enter late
ROWS = [
    # xl, xr, c, n, tl, tr
    (30.4, 30.4, 0, 5, 28.7, np.inf),
    (29.1, 29.1, 1, 13, 28.7, np.inf),
    (31.0, 31.0, -1, 13, 28.7, np.inf),
    (29.5, 30.5, 2, 7, 28.7, np.inf),
    (20.2, 20.2, 0, 3, 19.5, 24.0),
    (21.0, 21.0, 1, 2, 19.5, 24.0),
    (20.4, 20.4, -1, 4, 19.5, 24.0),
    (20.4, 21.2, 2, 6, 19.5, 24.0),
    (2.5, 2.5, 0, 2, -np.inf, np.inf),
    (6.0, 6.0, -1, 9, -np.inf, 24.0),
]
SHAPES = [1.6, 3.0, 0.2, 1e-3, 1e-9, 0.0, -1e-9, -0.05, -1.2]


def data_of(rows, **weights):
    xl, xr, c, n, tl, tr = (np.array(v) for v in zip(*rows))
    x = np.column_stack([xl, xr])
    return sp.SurpyvalData(x, c, n, t=np.column_stack([tl, tr]), **weights)


def exactly(rows, shape, rate, gamma=0.0, hr=1.0):
    """The log-likelihood of ``rows`` with 60 digits."""
    with mp.workdps(60):
        a, b, start = mpf(float(shape)), mpf(float(rate)) * hr, mpf(gamma)

        def hazard(age):
            if age == np.inf:
                return -b / a if a < 0 else inf
            if age - start <= 0:
                return mpf(0)
            age = mpf(float(age)) - start
            return b * age if a == 0 else b / a * expm1(a * age)

        total = mpf(0)
        for xl, xr, c, n, tl, tr in rows:
            entry = hazard(tl)

            def alive(age):
                return exp(entry - hazard(age))

            if c == 1 and np.isfinite(tr):
                c, xr = 2, tr  # known to fail in its window
            if c == 0:
                term = log(b) + a * (mpf(xl) - start) + entry - hazard(xl)
            elif c == 1:
                term = entry - hazard(xl)
            else:
                term = log((1 if c == -1 else alive(xl)) - alive(xr))
            if np.isfinite(tr):
                term -= log(1 - alive(tr))
            total += n * term
        return float(total)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("rate", [1e-3, 0.2])
def test_the_log_likelihood_is_that_of_60_digits(shape, rate):
    every = data_of(ROWS)
    for gamma, hr in ((0.0, 1.0), (-1.5, 1.0), (1.25, 1.0), (0.0, 2.5)):
        ours = -sp.Gompertz._neg_ll_func(
            every, shape, rate, gamma, 0.0, 1.0, hr=hr
        )
        assert ours == pytest.approx(
            exactly(ROWS, shape, rate, gamma, hr), rel=1e-12
        )
    for row in ROWS:
        ours = -sp.Gompertz._neg_ll_func(
            data_of([row]), shape, rate, 0.0, 0.0, 1.0
        )
        exact = exactly([row], shape, rate)
        assert ours == pytest.approx(exact, rel=1e-11, abs=1e-13)


@pytest.mark.parametrize("shape", SHAPES)
def test_its_slope_is_that_of_60_digits(shape):
    """A search that is sent by a slope of lost digits goes astray."""
    data, rate = data_of(ROWS), 1e-3
    slope = grad(
        lambda v: -sp.Gompertz._neg_ll_func(data, v[0], v[1], 0.0, 0.0, 1.0)
    )(np.array([shape, rate]))
    with mp.workdps(60):
        for i, step in enumerate((1e-6, 1e-9)):
            up, down = [shape, rate], [shape, rate]
            up[i] += step
            down[i] -= step
            wide = up[i] - down[i]
            exact = (exactly(ROWS, *up) - exactly(ROWS, *down)) / wide
            assert slope[i] == pytest.approx(exact, rel=1e-5, abs=1e-5)


def test_the_example_of_the_issue():
    x, c = [4.9, 34.9, 14.2, 4.2, 11.4], [0, -1, -1, 1, -1]
    n, entry = [37, 13, 6, 11, 2], [4.3, 28.7, -np.inf, 1.4, 10.0]
    data = sp.SurpyvalData(x, c, n, tl=entry)
    params = 1.58477925, 9.92179694e-04, 0.0, 0.0, 1.0
    assert -sp.Gompertz._neg_ll_func(data, *params) == pytest.approx(
        -7.3587, abs=1e-4
    )
    # One law ever steeper at the age 4.9 explains every row: no maximum
    with pytest.raises(NoFiniteMaximumError, match="has no maximum"):
        sp.Gompertz.fit(x, c, n, tl=entry)
    # The likelihood is right on the way there too
    rows = [(*2 * (a,), k, m, e, np.inf) for a, k, m, e in zip(x, c, n, entry)]
    steep = 100.0, 1e-211
    value = -sp.Gompertz._neg_ll_func(data, *steep, 0.0, 0.0, 1.0)
    assert value == pytest.approx(exactly(rows, *steep))
    assert value > 100


def test_zeros_are_behind_a_unit_that_entered_late():
    """They leave its likelihood as it is, and weigh on the other units."""
    params = 1.6, 1e-3, 0.0
    late, rest = ROWS[:8], ROWS[8:]
    share = -sp.Gompertz._neg_ll_func(data_of(rest), *params, 0.3, 1.0)
    both = -sp.Gompertz._neg_ll_func(data_of(ROWS), *params, 0.3, 1.0)
    assert both == pytest.approx(share + exactly(late, *params[:2]), rel=1e-12)


def test_weights_count_as_units_do():
    rows = [(*row[:3], 1, *row[4:]) for row in ROWS]
    counts = np.array([row[3] for row in ROWS])
    weighted = sp.Gompertz._neg_ll_func(
        data_of(rows, w=counts), 1.6, 1e-3, 0.0, 0.0, 1.0
    )
    units = sp.Gompertz._neg_ll_func(data_of(ROWS), 1.6, 1e-3, 0.0, 0.0, 1.0)
    # (weights are scaled to sum to the units)
    assert weighted * counts.sum() / len(rows) == pytest.approx(units)
