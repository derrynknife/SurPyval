"""The at-risk sums of the censoring and entry distributions with late
entries, against exact fractions.

They were differences of two running sums. With sampling weights over many
orders of magnitude, the heavy rows entering late, the difference was
rounding: a Fine-Gray weight could come out below 0, and the coefficient a
quarter of a standard error off.
"""

import warnings
from fractions import Fraction

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from surpyval import FineGray
from surpyval.univariate.competing_risks.regression import fine_gray
from surpyval.utils.ipcw import censoring_factors, entry_factors
from surpyval.utils.window_sums import WindowSums, at_risk_counts


def _heavy_rows_late(seed, n=30, orders=16):
    """Rows whose weight grows with their entry time, over ``orders``
    powers of ten."""
    r = np.random.default_rng(seed)
    tl = np.where(r.random(n) < 0.7, np.round(r.uniform(0, 5, n), 1), 0.0)
    x = np.round(tl + 0.1 + r.exponential(2, n), 1)
    w = 10 ** (orders * tl / 5 - orders / 2) * r.uniform(0.5, 2, n)
    e = r.choice(np.array(["a", "b", None], dtype=object), n)
    return x, tl, w, e, r.normal(size=n)


def _exact_sum(w, rows):
    return sum((Fraction(float(v)) for v in w[rows]), Fraction(0))


@pytest.mark.parametrize("seed", range(6))
def test_the_censoring_and_entry_factors_keep_their_digits(seed):
    x, tl, w, e, _ = _heavy_rows_late(seed)
    out = np.array([v is None for v in e])
    for ties in ("censoring_first", "events_first"):
        times, factor = censoring_factors(x, out, w, ties, tl)
        want = []
        for t in times:
            here = (x == t) & out
            stays = (x >= t) if ties == "censoring_first" else (x > t) | here
            at_risk = _exact_sum(w, (tl < t) & stays)
            want.append(
                float(1 - _exact_sum(w, here) / at_risk) if at_risk else 1.0
            )
        assert_allclose(factor, want, rtol=1e-12, atol=1e-15)
    times, factor = entry_factors(x, tl, w)
    want = []
    for s in times:
        earlier = _exact_sum(w, (tl < s) & (x > s))
        want.append(float(earlier / (earlier + _exact_sum(w, tl == s))))
    assert_allclose(factor, want, rtol=1e-12)


@pytest.mark.parametrize("seed", range(4))
def test_a_fine_gray_fit_has_no_weight_below_0(seed):
    """And the coefficient and its robust variance exist."""
    x, tl, w, e, z = _heavy_rows_late(seed, n=40)
    sets = fine_gray._entry_risk_sets(
        x, tl, np.where(e == None, 1, 0), w, e == "a", e == "b"  # noqa: E711
    )
    assert np.all(sets.competing_over_G >= 0) and np.all(sets.G_t >= 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = FineGray.fit(x, z[:, None], e, event="a", w=w, tl=tl)
    assert np.all(np.isfinite(fit.beta))
    assert np.all(np.isfinite(fit.covariance()))


def test_no_proof_with_a_weight_below_0(monkeypatch):
    """The likelihood is concave only if no weight is negative."""
    x, tl, _, e, z = _heavy_rows_late(1, n=40)
    assert FineGray.fit(x, z[:, None], e, event="a", tl=tl).maximum == (
        "verified"
    )
    whole = fine_gray._entry_risk_sets

    def spoilt(*args):
        sets = whole(*args)
        carried = sets.competing_over_G.copy()
        carried[np.flatnonzero(carried)[-1]] *= -1e-9
        return sets._replace(competing_over_G=carried)

    monkeypatch.setattr(fine_gray, "_entry_risk_sets", spoilt)
    model = FineGray.fit(x, z[:, None], e, event="a", tl=tl)
    assert model.maximum != "verified" and model.maximum_gap is None


def test_whole_counts_are_added_up_exactly_either_way():
    r = np.random.default_rng(5)
    for m in (1, 4, 9):
        first, last = r.integers(0, m + 1, (2, 50))
        n = r.integers(0, 2**40, 50).astype(float)
        quick = at_risk_counts(first, last, n, m)
        assert_array_equal(quick, WindowSums(first, last, m).by_time(n))


@pytest.mark.parametrize("ties", ["censoring_first", "events_first"])
@pytest.mark.parametrize("late", [False, True])
def test_a_factor_is_what_stays_and_not_one_less_what_leaves(ties, late):
    """One heavy unit censored beside a light one: 1 less a share of 1 -
    1e-15 has one digit left."""
    x, out = np.array([1.0, 2.0, 2.0, 3.0]), np.array([0, 1, 0, 0]) == 1
    n = np.array([1.5, 1e15 + 0.5, 0.3, 0.7])
    tl = np.zeros(4) if late else None
    _, factor = censoring_factors(x, out, n, ties, tl)
    stays = 1.0 if ties == "censoring_first" else 0.7
    assert_allclose(factor, [1, stays / (stays + 1e15 + 0.5), 1], rtol=1e-15)
