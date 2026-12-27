"""A censored life lies inside its own truncation window (#2437): one left
censored at ``x`` that entered at ``tl`` is ``(tl, x]``, one right censored
at ``x`` whose window ends at ``tr`` is ``(x, tr]``. The copulas counted them
from birth, and to infinity, and divided by the window's chance all the same,
so that a row's "chance" could be above 1."""

import itertools

import numpy as np
import pytest

import surpyval as sp
from surpyval.multivariate import (
    AMH,
    Clayton,
    CopulaRegression,
    Frank,
    Gaussian,
    Gumbel,
    Independence,
    Joe,
    MultivariateSurpyvalData,
    StudentT,
)

W = sp.Weibull
UNIT = W.from_params([1.0, 1.0])
CODES = (0, 1, -1, 2)
#: A window about the lives below, of each kind
KINDS = {
    "none": (-np.inf, np.inf),
    "entry": (0.5, np.inf),
    "end": (-np.inf, 2.5),
    "both": (0.5, 2.5),
}


def _as_intervals(c, t, x, xl, xr):
    """The same rows with each censored value that has an end to its window on
    that side given as an interval, by hand."""
    c, xl, xr = c.copy(), xl.copy(), xr.copy()
    for i, d in np.ndindex(c.shape):
        low, high = t[i, d]
        if c[i, d] == -1 and np.isfinite(low):
            c[i, d], xl[i, d], xr[i, d] = 2, low, x[i, d]
        elif c[i, d] == 1 and np.isfinite(high):
            c[i, d], xl[i, d], xr[i, d] = 2, x[i, d], high
    return c, xl, xr


def _every_row(series):
    """A row for every code of each series in every kind of window (for three
    series the third takes each in turn)."""
    cells = list(itertools.product(CODES, KINDS))
    rows = list(itertools.product(cells, cells))
    if series == 3:
        rows = [(*r, cells[(5 * i) % 16]) for i, r in enumerate(rows)]
    c = np.array([[cell[0] for cell in r] for r in rows])
    t = np.array([[KINDS[cell[1]] for cell in r] for r in rows])
    place = np.random.default_rng(1).uniform(0.9, 1.6, c.shape)
    return c, t, place, place - 0.2, place + 0.3


FAMILIES = [
    (Clayton, [2.0]),
    (Clayton.rotated(90), [2.0]),
    (Gumbel, [2.0]),
    (Joe.rotated(180), [2.0]),
    (Frank, [-4.0]),
    (AMH, [0.5]),
    (Independence, []),
    (Gaussian, [0.6]),
    (StudentT, [0.6, 4.0]),
]


@pytest.mark.parametrize("family, params", FAMILIES)
def test_every_pair_of_codes_in_every_window(family, params):
    c, t, x, xl, xr = _every_row(2)
    values = []
    for codes, low, high in ((c, xl, xr), _as_intervals(c, t, x, xl, xr)):
        data = MultivariateSurpyvalData(x, c=codes, t=t, xl=low, xr=high)
        dims = [family._prepare_dim(UNIT, *data.dimension(d)) for d in (0, 1)]
        values.append(family._pair_loglik(params, *dims))
    np.testing.assert_array_equal(*values)
    # A row known to lie in its window has a chance of at most 1
    ranges = np.all(c != 0, axis=1)
    assert ranges.any() and np.all(values[0][ranges] <= 1e-12)


def test_the_codes_of_the_data_stay_as_they_were_given():
    c, t, x, xl, xr = _every_row(2)
    data = MultivariateSurpyvalData(x, c=c, t=t, xl=xl, xr=xr)
    np.testing.assert_array_equal(data.c, c)
    again = MultivariateSurpyvalData.from_dict(data.to_dict())
    np.testing.assert_array_equal(again.c, c)
    np.testing.assert_array_equal(again.dimension(1)[1], data.dimension(1)[1])


def _some_rows(series, n=48):
    """Lives of a Clayton copula, seen with every code in every window."""
    margins = [W.from_params([2.0, 1.5]), W.from_params([2.5, 2.0])]
    margins += [W.from_params([3.0, 1.2])] * (series - 2)
    x = Clayton.from_params([2.0], margins[:2]).random(n, random_state=4)
    if series == 3:
        more = np.random.default_rng(5).uniform(0.8, 1.2, n)
        x = np.column_stack([x, x[:, 0] * more])
    rng = np.random.default_rng(6)
    c = rng.choice(CODES, x.shape)
    c[: n // 3] = 0
    t = np.full((n, series, 2), [-np.inf, np.inf])
    for d, end in np.ndindex(series, 2):
        some = rng.random(n) < 0.5
        t[some, d, end] = x[some, d] * (0.5, 2.0)[end]
    return x, c, t, 0.8 * x, 1.3 * x


def _both_ways(fit, series=2, **options):
    x, c, t, xl, xr = _some_rows(series)
    by_hand = _as_intervals(c, t, x, xl, xr)
    assert not np.array_equal(by_hand[0], c)
    for codes, low, high in ((c, xl, xr), by_hand):
        yield fit(x, c=codes, t=t, xl=low, xr=high, **options)


@pytest.mark.parametrize("how", ["IFM", "MLE"])
@pytest.mark.parametrize("family", [Clayton, Gaussian])
def test_fits_of_the_same_lives_given_both_ways(family, how):
    one, two = _both_ways(family.fit, margins=[W, W], how=how)
    # (the margins of IFM are the fits of one life, whose searches start from
    # the codes: they stop within about 1e-6 of each other, and the joint
    # likelihood is not flat in them)
    close = {"rel": 1e-9} if how == "MLE" else {"rel": 0.0, "abs": 1e-5}
    assert one.neg_ll() == pytest.approx(two.neg_ll(), **close)
    np.testing.assert_allclose(one.params, two.params, rtol=1e-5)
    for a, b in zip(one.margins, two.margins):
        np.testing.assert_allclose(a.params, b.params, rtol=1e-5)
    assert one.maximum == two.maximum
    np.testing.assert_allclose(one.covariance(), two.covariance(), rtol=1e-4)


@pytest.mark.parametrize("family", [Clayton, Frank, Gaussian])
def test_three_series(family):
    held = [W.from_params([2.0, 1.5]), W.from_params([2.5, 2.0])]
    held += [W.from_params([2.0, 1.4])]
    one, two = _both_ways(family.fit, 3, margins=held)
    assert one.neg_ll() == two.neg_ll()
    np.testing.assert_array_equal(one.params, two.params)


@pytest.mark.parametrize("how", ["IFM", "MLE"])
def test_a_regression(how):
    Z = np.tile([0.0, 1.0], 24)[:, None]
    one, two = _both_ways(
        CopulaRegression.fit,
        Z=[Z, Z],
        copula=Clayton,
        margins=[sp.PH(W), sp.AFT(W)],
        how=how,
    )
    assert one.neg_ll() == pytest.approx(two.neg_ll(), rel=1e-9)
    np.testing.assert_allclose(one.params, two.params, rtol=1e-5)


def test_the_two_examples_of_the_issue():
    x = np.array([[1.0, 3.0], [0.8, 0.85], [0.5, 0.9], [1.4, 1.1]])
    for code, window, entry, value, theta in (
        (-1, [0.6, 2.5], 0, 5.95958, 3.8647),
        (1, [2.0, 3.2], 1, 9.65778, 3.7766),
    ):
        c = np.zeros((4, 2), int)
        c[0, 1] = code
        t = np.full((4, 2, 2), [-np.inf, np.inf])
        t[0, :, entry] = window
        model = Clayton.fit(x, c=c, t=t, margins=[UNIT, UNIT])
        # (6.058 with 2.418, and 3.591, before)
        assert model.neg_ll() == pytest.approx(value, abs=1e-5)
        assert model.params[0] == pytest.approx(theta, abs=1e-4)


def test_an_offset_can_lie_past_a_window_that_opens_before_it():
    # A life that entered at 1 and had failed by 4, of a margin that starts
    # at 2: the entry is no bound on the offset, as the time failed by is
    x, c, t, xl, xr = _some_rows(2)
    x, t = x + 3.0, t.copy()
    t[..., 0] = np.where(np.isfinite(t[..., 0]), 1.0, -np.inf)
    t[..., 1] = np.inf
    c = np.where(c == 2, 0, c)
    margin = W.fit(x[:, 0], c=c[:, 0], tl=t[:, 0, 0], offset=True)
    assert margin.gamma > 1.0
    data = MultivariateSurpyvalData(x, c=c, t=t)
    from surpyval.multivariate.parametric.copula.copula import _JointMargin

    assert _JointMargin._gamma_upper(data, 0) == x[:, 0].min()
