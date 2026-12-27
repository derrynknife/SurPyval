"""A Beta4 far wider than the window its data were seen in is not taken for
its likelihood where that is rounding (#2043).

The probability of a window is a difference of two values of ``F``. On two
samples a member next to a limit of the family, with a support some 1e14
long, had a log-likelihood 27 and 2.5 too high, and was given for the fit:
worse than the one the search had found, and with a number that is not its
own.

The likelihoods here are worked out from the density alone, at 40 digits.
"""

import warnings

import numpy as np
import pytest
from scipy.stats import beta

import surpyval as sp
from surpyval.univariate.parametric.distributions._beta4_limits import (
    Differences,
    far_limits,
)
from surpyval.utils.surpyval_data import SurpyvalData

mp = pytest.importorskip("mpmath")


def _seen_in_a_window(k):
    r = np.random.default_rng([2043, 2299, k])
    p, q = r.uniform(1.5, 4.5, 2)
    n, cut = int(r.integers(60, 151)), r.uniform(0.05, 0.4)
    tr = round(float(beta.ppf(1 - cut, p, q)), 2)
    tl = round(float(beta.ppf(r.uniform(0.05, 0.2), p, q)), 2)
    x = r.beta(p, q, 6 * n)
    return x[(x < tr) & (x > tl)][:n], tl, tr


def _exact(log_f, start, end, x, tl, tr):
    """The negative log-likelihood of the law with a density of
    ``exp(log_f)`` times some constant between ``start`` and ``end``."""
    with mp.workdps(40):
        low, high = max(mp.mpf(float(tl)), start), min(mp.mpf(float(tr)), end)
        x = [mp.mpf(float(v)) for v in x]
        top = log_f(x[0])
        cuts = [low + (high - low) * mp.mpf(j) / 8 for j in range(9)]
        seen = mp.quad(lambda v: mp.exp(log_f(v) - top), cuts)
        return float(len(x) * mp.log(seen) - sum(log_f(v) - top for v in x))


def _exact_beta4(params, x, tl, tr):
    p, q, a, b = (mp.mpf(float(v)) for v in params)

    def log_f(v):
        return (p - 1) * mp.log(v - a) + (q - 1) * mp.log(b - v)

    return _exact(log_f, a, b, x, tl, tr)


def _exact_gamma(shape, scale, start, x, tl, tr):
    k, s, a = (mp.mpf(float(v)) for v in (shape, scale, start))

    def log_f(v):
        return (k - 1) * mp.log(v - a) - (v - a) / s

    return _exact(log_f, a, mp.inf, x, tl, tr)


@pytest.mark.parametrize("k, before", [(39, -84.4532260), (29, -126.0167910)])
def test_the_fit_is_no_worse_than_the_search_found(k, before):
    # ``before``: that of SurPyval 0.35. The members it was moved to have
    # -79.333 and -125.696, and were given as -106.133 and -128.183
    x, tl, tr = _seen_in_a_window(k)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.Beta4.fit(x, tl=tl, tr=tr)
    exact = _exact_beta4(model.params, x, tl, tr)
    assert model.neg_ll() == pytest.approx(exact, abs=1e-6)
    assert exact < before + 1e-6
    assert model.params[3] - model.params[2] < 1e3
    # (no limit of the family is as likely)
    assert model.maximum == "unverified"
    data = model.surv_data
    assert all(limit.neg_ll > exact for limit in far_limits(data))


def test_an_answer_that_is_right_where_it_could_be_rounding_is_kept():
    # Lives all over their window: the search ends 9e9 below them, where its
    # likelihood is right to 4e-8 by the integral. It was dropped unseen for
    # a member next to a limit, 0.039 less likely
    r = np.random.default_rng([2043, 3333, 72])
    r.choice(4), r.uniform(size=2), r.choice(3), r.choice(3)
    r.uniform(), r.random(), r.uniform(), r.choice(2)
    x = (100 + 1000 * r.uniform(0.59, 0.76, 105))[:100]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.Beta4.fit(x, tl=690.0, tr=860.0)
    exact = _exact_beta4(model.params, x, 690.0, 860.0)
    assert model.neg_ll() == pytest.approx(exact, abs=1e-6)
    assert exact < 513.540713 + 1e-6
    rows = Differences.of(model.surv_data)
    assert rows.lost_by(model.params)
    assert rows.right(sp.Beta4, model.params)


def _members(spread):
    """Laws ``spread`` wide about the window, at both ends of the family."""
    for p, q in ((2.0, 1e5), (1e5, 2.0), (3e4, 1e5), (40.0, 1e4)):
        width = spread * np.sqrt((p + q) ** 2 * (p + q + 1) / (p * q))
        start = 0.45 - width * p / (p + q)
        if start < 0.23 and start + width > 0.66:
            yield p, q, start, start + width


@pytest.mark.parametrize("spread", [0.3, 10.0, 1e3, 1e5, 1e7, 1e10, 1e13])
def test_what_rounding_takes_is_known(spread):
    x, tl, tr = _seen_in_a_window(39)
    data = SurpyvalData(x, tl=tl, tr=tr)
    rows = Differences.of(data)
    assert (rows.low, rows.high, rows.n) == (0.23, 0.66, 94)
    assert rows.seen.all()
    for member in _members(spread):
        given = sp.Beta4._neg_ll_func(data, *member, 0.0, 0.0, 1.0)
        off = abs(given - _exact_beta4(member, x, tl, tr))
        lost = rows.lost_by(member)
        assert lost or off < 1e-6
        # (with room at 1e-6 itself, for another processor)
        right = rows.right(sp.Beta4, member)
        assert off < 2e-6 if right else off > 5e-7
        # (where it begins in between hangs on the law)
        assert lost or spread < 1e7
        assert not lost or spread > 10
    for shape in (2.0, 300.0):
        scale = spread / np.sqrt(shape)
        start = min(0.45 - shape * scale, 0.2)
        given = sp.Gamma._neg_ll_func(data, shape, 1 / scale, start, 0.0, 1.0)
        off = abs(given - _exact_gamma(shape, scale, start, x, tl, tr))
        lost = rows.lost_by_gamma(start, shape, scale)
        assert lost or off < 1e-6
        # (where it begins in between hangs on the law)
        assert lost or spread < 1e7
        assert not lost or spread > 10


def test_which_rows_take_a_difference():
    wide = (2.0, 1e5, -1e9, 1e14)
    x = np.array([0.3, 0.4, 0.6])
    # A value alone, or a window open at one side, takes none
    for given in ({}, {"tl": 0.2}, {"tr": 0.7}):
        rows = Differences.of(SurpyvalData(x, **given))
        assert rows.n.size == 0
        assert not rows.lost_by(wide)
        assert not rows.lost_by_gamma(-1e9, 2.0, 1e9)
    # An interval takes one with no window too
    rows = Differences.of(SurpyvalData(xl=x, xr=x + 0.1))
    assert rows.n.sum() == 3 and not rows.seen.any()
    assert rows.lost_by(wide) and rows.lost_by_gamma(-1e9, 2.0, 1e9)
    assert not rows.lost_by((2.0, 3.0, 0.0, 1.0))
    # and one that is no law at all is lost
    assert rows.lost_by((np.nan, 3.0, 0.0, 1.0))
    assert not rows.right(sp.Beta4, (np.nan, 3.0, 0.0, 1.0))
