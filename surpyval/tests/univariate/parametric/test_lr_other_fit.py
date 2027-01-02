"""Likelihood-ratio intervals on a parameter of an offset model where the walk
lost the best fit of the others (#2043).

With one parameter held, the others can fit about as well with the offset near
the lives as far below them. The walk to an end stays with one of the two, and
stopped where that one left the region, or where rounding lost it, though the
other was inside: at 15.70 for an offset that has no lower end, and in silence
at a shape of 90,500 that has no upper one.

Each open side is held here to a likelihood of the test's own, at points far
past the old end.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import log_ndtr
from scipy.stats import chi2

import surpyval as sp

INF = np.inf

#: 20 lives, 10 of them still running at 29.96
SOME_FAIL = np.array(
    [29.96, 29.96, 29.96, 25.8264, 28.1579, 29.96, 23.1576, 25.1954, 29.96]
    + [29.96, 29.96, 29.3721, 29.96, 27.6314, 24.6965, 23.7708, 29.96]
    + [29.96, 29.96, 25.4193]
)

#: Lives entered at 6.97, seen until 14.449, some of them only to 13.31
ENTERED = np.array(
    [8.131, 14.449, 14.449, 14.437, 13.287, 14.449, 14.449, 13.316, 9.702]
    + [14.449, 10.246, 14.449, 10.171, 9.456, 6.994, 14.449, 14.378, 14.449]
    + [14.449, 14.178, 14.449, 11.06, 9.182, 14.449, 13.592, 13.15, 11.367]
    + [12.201, 11.982, 14.449, 8.597, 14.449, 14.449, 14.449, 8.982, 14.449]
    + [12.62, 8.351, 9.718, 9.07, 14.449, 8.964, 12.867, 7.507, 12.514]
    + [14.449, 14.449, 14.449, 13.765, 8.417, 14.449, 8.765, 14.449, 14.449]
    + [7.568, 12.382, 11.703, 12.489, 7.797, 14.449, 14.449, 14.449]
)


def _fit(family, x, **data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return getattr(sp, family).fit(x, offset=True, **data)


def _least(nll, starts):
    found = [
        minimize(
            nll,
            start,
            method="Nelder-Mead",
            options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 4000},
        ).fun
        for start in starts
    ]
    return min(found)


def test_an_offset_with_no_lower_end():
    failed = SOME_FAIL < 29.96
    model = _fit("LogNormal", SOME_FAIL, c=(~failed).astype(int), lfp=True)

    def deviance(offset):
        """The least at ``offset``, over the place, the spread and the
        share that fails."""

        def nll(u):
            sigma = np.exp(u[1]) / (u[0] - offset)
            if not (u[0] > offset and 0 < sigma < 50):
                return 1e10
            share = 1 / (1 + np.exp(-u[2]))
            z = np.log((SOME_FAIL - offset) / (u[0] - offset)) / sigma
            log_f = -(z**2) / 2 - np.log(2 * np.pi) / 2
            log_f = log_f - np.log(sigma * (SOME_FAIL - offset))
            alive = 1 - share + share * np.exp(log_ndtr(-z))
            return -np.where(
                failed, np.log(share) + log_f, np.log(alive)
            ).sum()

        starts = [[p, s, 0.0] for p in (26, 29) for s in (0.0, 1.0)]
        return 2 * (_least(nll, starts) - model.neg_ll())

    assert deviance(15.7) == pytest.approx(1.948, abs=2e-3)
    assert deviance(-1000.0) < 2.8 and deviance(-1e4) < 2.8
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        low, high = model.param_cb("gamma", alpha_ci=0.05, method="lr")
    assert (low, high) == (-INF, 23.1576)
    # (its upper end is the edge, and says so)
    assert not [w for w in said if "not confirmed" in str(w.message)]


def test_a_shape_with_no_upper_end():
    # Inspections, zeros, and 3 still running at 21
    n = np.array([20, 3, 4, 4, 5, 8, 13, 14, 9, 12, 5, 3, 3])
    low = np.r_[0, np.round(5.6 + 1.4 * np.arange(11), 1), 21]
    high = np.r_[0, np.round(7.0 + 1.4 * np.arange(11), 1), 21]
    c = np.r_[0, np.full(11, 2), 1]
    model = _fit("ExpoWeibull", np.c_[low, high], c=c, n=n, zi=True)
    zeros = 20 * np.log(20 / 103) + 83 * np.log(83 / 103)

    def deviance(beta):
        """The least at ``beta``, over the place, the spread and ``mu``. The
        share of zeros has a likelihood of its own."""

        def nll(u):
            # ((t - gamma) / alpha) ** beta, with alpha beta times a spread
            z = np.r_[low[1:], INF] - u[0]
            with np.errstate(all="ignore"):
                at = np.maximum(z / (beta * np.exp(u[1])), -1.0)
                H = np.exp(beta * np.log1p(at))
                F = (-np.expm1(-H)) ** np.exp(u[2])
            F[-1] = 1.0
            inside = np.diff(F)
            if not (np.isfinite(inside).all() and (inside > 0).all()):
                return 1e10
            return -(n[1:] * np.log(inside)).sum()

        starts = [[p, s, m] for p in (13, 16) for s in (1, 2) for m in (0, 2)]
        return 2 * (_least(nll, starts) - zeros - model.neg_ll())

    crit = chi2.ppf(0.8, 1)
    assert deviance(10.27) == pytest.approx(1.544, abs=2e-3)
    for beta in (1e3, 1e5, 1e7):
        assert deviance(beta) < 1.58 < crit
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # (the upper end at 80%)
        ask = dict(alpha_ci=0.1, bound="upper", method="lr")
        assert model.param_cb("beta", **ask) == INF


def test_a_spread_with_no_upper_end_is_left_open():
    tr = np.full(62, INF)
    tr[[0, 8, 12, 14, 25, 28, 34, 44, 51, 54, 55]] = 13.31
    c = (ENTERED == 14.449).astype(int)
    model = _fit("LogNormal", ENTERED, c=c, tl=6.97, tr=tr, lfp=True)
    # (the offset runs off, towards a Normal)
    assert model.maximum == "no finite maximum"

    def deviance(sigma):
        """The least at ``sigma``, with every unit failing in the end: over
        the offset and the location, which goes with sigma's square."""

        def nll(u):
            if not np.exp(u[0]) > 0.021:
                return 1e10  # (the offset past the entry)
            y = np.log(np.array([6.97, 13.31, 14.449]) - 6.99 + np.exp(u[0]))
            mu = -np.exp(u[1]) * sigma**2
            at = np.log(ENTERED - 6.99 + np.exp(u[0]))
            z, (entry, early, _) = (at - mu) / sigma, (y - mu) / sigma
            log_f = -(z**2) / 2 - np.log(2 * np.pi) / 2 - np.log(sigma) - at
            event = np.where(c == 0, log_f, log_ndtr(-z))
            past = log_ndtr(-entry)
            gone = np.log1p(-np.exp(log_ndtr(-early) - past))
            return -(event - past - np.where(np.isfinite(tr), gone, 0)).sum()

        starts = [[g, a] for g in (0.0, 2.0, 3.5) for a in (-3.0, 0.0, 1.0)]
        return 2 * (_least(nll, starts) - model.neg_ll())

    crit = chi2.ppf(0.95, 1)
    assert max(deviance(sigma) for sigma in (1.385, 5.0, 20.0)) < crit
    with pytest.warns(RuntimeWarning, match="no upper end short of the edge"):
        ask = dict(alpha_ci=0.025, bound="upper", method="lr")
        assert model.param_cb("sigma", **ask) == INF
