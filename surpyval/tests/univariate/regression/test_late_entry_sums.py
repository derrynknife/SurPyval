"""Risk-set sums with late entries.

A risk set's sum used to be that of every row that has not left less that
of the rows still to enter. Where those have by far the larger risks (exp
of 20 to 60 times larger here), the difference was rounding: the weighted
Cox, Fine-Gray and case-cohort fits stopped up to 4 in log-likelihood
below their maximum, some of them called "verified", or failed. The sums
are now taken over each risk set itself. The references are summed term by
term in 50 digits.
"""

import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose

from surpyval import CoxPH, FineGray
from surpyval.univariate.regression.proportional_hazards._weighted_cox import (
    WeightedCox,
)
from surpyval.utils.window_sums import WindowSums

mp = pytest.importorskip("mpmath")


def _three_groups(seed):
    """Three groups under observation one after another, whose covariate is
    about a level of its own; in each the order of the failures is that of
    the covariate but for one pair, so the coefficient is large, and
    finite."""
    r = np.random.default_rng(seed)
    x, z, tl = [], [], []
    for group in range(3):
        k = int(r.integers(3, 6))
        x.append(np.sort(r.uniform(0.2, 1, k)) + 2 * group)
        zs = np.sort(r.uniform(0, 1, k))[::-1]
        i = int(r.integers(0, k - 1))
        zs[i + 1] = zs[i] - 10 ** r.uniform(-4, -1)
        zs[i], zs[i + 1] = zs[i + 1], zs[i]
        z.append(zs + r.uniform(-1, 1))
        tl.append(np.full(k, 2.0 * group))
    x, z, tl = map(np.concatenate, (x, z, tl))
    return x, z, tl, np.round(r.uniform(0.5, 2, x.size), 2)


def _partial(b, x, z, tl, died, w):
    """Breslow's weighted log partial likelihood and its two derivatives at
    ``b``, each risk set summed on its own in 50 digits."""
    value = slope = curvature = mp.mpf(0)
    zs = [mp.mpf(float(v)) for v in z]
    risk = [mp.mpf(float(q)) * mp.exp(b * v) for q, v in zip(w, zs)]
    for j in np.flatnonzero(died):
        at_risk = np.flatnonzero((tl < x[j]) & (x >= x[j]))
        total = mp.fsum(risk[k] for k in at_risk)
        mean = mp.fsum(risk[k] * zs[k] for k in at_risk) / total
        spread = mp.fsum(risk[k] * (zs[k] - mean) ** 2 for k in at_risk)
        wj = mp.mpf(float(w[j]))
        value += wj * (b * zs[j] - mp.log(total))
        slope += wj * (zs[j] - mean)
        curvature += wj * spread / total
    return value, slope, curvature


def _shortfall(beta, *data):
    """How far the log-likelihood at ``beta`` is below its maximum."""
    with mp.workdps(50):
        b = mp.mpf(float(beta))
        start, slope, curvature = _partial(b, *data)
        low, high, step = b, b, mp.mpf(1)
        while _partial(low, *data)[1] < 0:
            low, step = low - step, 2 * step
        step = mp.mpf(1)
        while _partial(high, *data)[1] > 0:
            high, step = high + step, 2 * step
        value = start
        for _ in range(200):
            low, high = (b, high) if slope > 0 else (low, b)
            there = b + slope / curvature
            if not low < there < high:
                there = (low + high) / 2
            moved, b = abs(there - b), there
            value, slope, curvature = _partial(b, *data)
            if moved < mp.mpf(10) ** -30 * (1 + abs(b)):
                break
        return float(value - start)


def _quietly(fit):
    with warnings.catch_warnings():
        # (few events per coefficient; and no more than that)
        warnings.filterwarnings("ignore", message=".*events for.*")
        warnings.filterwarnings("ignore", message=".*effective sample.*")
        # (Prentice's variance is that of Self-Prentice's fit, whose risk
        # sets are without the case: here it has no maximum)
        warnings.filterwarnings("ignore", message="The case-cohort fit.*")
        return fit()


@pytest.mark.parametrize("seed", range(12))
def test_a_fit_reaches_its_maximum_whatever_the_risks_still_to_enter(seed):
    x, z, tl, w = _three_groups(seed)
    died, ones = np.ones(x.size, bool), np.ones(x.size)
    weighted = _quietly(
        lambda: CoxPH.fit(x, z[:, None], tl=tl, w=w, tie_method="breslow")
    )
    short = _shortfall(weighted.beta[0], x, z, tl, died, w)
    assert weighted.maximum == "verified"
    assert short <= weighted.maximum_gap + 1e-15
    fine_gray = _quietly(
        lambda: FineGray.fit(
            x, z[:, None], np.full(x.size, "a"), event="a", tl=tl
        )
    )
    assert _shortfall(fine_gray.beta[0], x, z, tl, died, ones) < 1e-12
    # (the coefficient that the plain fit, whose sums were right, gives)
    plain = CoxPH.fit(x, z[:, None], tl=tl, tie_method="breslow")
    np.testing.assert_allclose(fine_gray.beta, plain.beta, rtol=1e-7)


@pytest.mark.parametrize("seed", range(12))
def test_a_case_cohort_fit_reaches_its_maximum(seed):
    """Prentice's risk sets: the subcohort under observation, and the case
    itself, which enters just before its event. (With seed 5 a step of the
    search went to where no information is left, and the fit was refused
    for "a covariate column is constant".)"""
    x, z, tl, _ = _three_groups(seed)
    sub = np.zeros(x.size, bool)
    for group in range(3):
        of_group = np.flatnonzero(tl == 2.0 * group)
        sub[of_group[-1]] = sub[of_group[-3]] = True
    enters = np.where(
        sub, tl, np.maximum(tl, x - np.min(np.diff(np.unique(x))) / 2)
    )
    data = (x, z, enters, np.ones(x.size, bool), np.ones(x.size))
    fit = _quietly(
        lambda: CoxPH.fit_case_cohort(
            x, z[:, None], sub, 60, tl=tl, method="prentice"
        )
    )
    assert fit.maximum == "verified"
    assert _shortfall(fit.beta[0], *data) < 1e-12


def test_the_score_residuals_keep_their_digits():
    x, z, tl, w = _three_groups(3)
    ones, z = np.ones(x.size), z - z.mean()
    lik = WeightedCox(x, 0 * ones, ones, w, tl, z[:, None], "breslow")
    beta = np.array([25.0])
    given = lik.score_residuals(beta)[:, 0]
    with mp.workdps(50):
        zs = [mp.mpf(float(v)) for v in z]
        risk = [mp.exp(25 * v) for v in zs]
        want = [mp.mpf(0)] * x.size
        for j in range(x.size):
            at_risk = np.flatnonzero((tl < x[j]) & (x >= x[j]))
            wr = {k: mp.mpf(float(w[k])) * risk[k] for k in at_risk}
            total = mp.fsum(wr.values())
            mean = mp.fsum(wr[k] * zs[k] for k in at_risk) / total
            want[j] += zs[j] - mean
            for k in at_risk:
                want[k] -= (
                    risk[k] * (zs[k] - mean) * mp.mpf(float(w[j])) / total
                )
    np.testing.assert_allclose(
        given, [float(v) for v in want], rtol=1e-9, atol=1e-12
    )


def test_no_proof_where_the_risks_underflow():
    """Beyond a spread of 600 in the linear predictor the least risks lose
    their digits on the way to 0, and a proof made of them is none."""
    x, z, tl, w = _three_groups(0)
    ones = np.ones(x.size)
    lik = WeightedCox(x, 0 * ones, ones, w, tl, z[:, None], "breslow")
    beta = np.array([700.0 / np.ptp(z)])
    _, score, info = lik.derivatives(beta)
    found, _, _, gap = lik.prove(beta, score, info)
    assert gap is None and found is beta


def test_window_sums_are_the_matrix_products():
    r = np.random.default_rng(4)
    for m in (1, 2, 3, 7, 8, 33):
        first = r.integers(0, m + 1, 40)
        last = r.integers(0, m + 1, 40)  # (some windows are empty)
        inside = (first <= np.arange(m)[:, None]) & (
            np.arange(m)[:, None] < last
        )
        sums = WindowSums(first, last, m)
        # (whole numbers, so that every sum is exact)
        rows = r.integers(-9, 9, (40, 2, 3)).astype(float)
        times = r.integers(-9, 9, m).astype(float)
        np.testing.assert_array_equal(
            sums.by_time(rows), np.einsum("tr,rab->tab", inside, rows)
        )
        np.testing.assert_array_equal(sums.by_row(times), times @ inside)


def test_rows_split_at_every_event_time_are_fitted():
    """Then no row is at risk before its own last event time, and the
    residuals ask for sums over nothing, which stopped the fit with "need
    at least one array to concatenate"."""
    rng = np.random.default_rng(3)
    x = np.arange(1.0, 25.0)
    c, w = (rng.random(24) < 0.3).astype(int), rng.uniform(0.5, 2.0, 24)
    Z = rng.normal(size=(24, 1))
    whole = CoxPH.fit(x, Z, c=c, w=w)
    # the same units, a row for each stretch between two ages
    rows = [(i, j) for i in range(24) for j in range(i + 1)]
    unit, end = (np.array(v) for v in zip(*rows, strict=True))
    split = CoxPH.fit(
        x[end],
        Z[unit],
        c=np.where(end == unit, c[unit], 1),
        tl=x[end] - 1.0,
        w=w[unit],
    )
    assert_allclose(split.beta, whole.beta, rtol=1e-10)
    # (the robust variance takes each row for a unit of its own)
    assert_allclose(split._neg_ll, whole._neg_ll, rtol=1e-12)
    changing = CoxPH.fit(x, Z, c=c, w=w, time_interaction={0: "log"})
    assert np.all(np.isfinite(changing.beta))


def test_a_stratum_without_the_cause_is_fitted():
    """It has no risk set, and adds nothing: the same error."""
    x = np.array([3.8, 4.1, 7.7, 2.6, 6.2, 7.1, 3.3, 2.4])
    e = np.array([2, 1, 1, 2, 2, 2, 2, 2])
    tl = np.array([1.5, 0.8, 2.7, 0.0, 5.5, 0.0, 0.0, 0.0])
    Z = np.array([2.1, -1.6, -1.7, -1.5, 0.8, 0.1, 1.1, 0.7])[:, None]
    s = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    both = FineGray.fit(x, Z, e=e, event=1, tl=tl, strata=s)
    one = FineGray.fit(x[:4], Z[:4], e=e[:4], event=1, tl=tl[:4])
    assert_allclose(both.beta, one.beta, rtol=1e-8)
