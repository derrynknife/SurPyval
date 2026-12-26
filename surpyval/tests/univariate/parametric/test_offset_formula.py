"""The peaks of a Gamma's and an InverseGaussian's likelihood with an offset
on complete data (``fitters.offset_formula``)."""

import warnings

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import digamma, gammaln

import surpyval as surv
from surpyval.univariate.parametric.fitters import offset_formula as formula
from surpyval.univariate.parametric.fitters.offset_formula import (
    formula_peak,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError


def _samples(seed, count):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < count:
        n = int(rng.integers(4, 60))
        x = rng.weibull(rng.choice([1.2, 2.0, 3.5]), n) * 10 + 3
        x = np.round(x) if rng.random() < 0.3 else x
        if np.ptp(x) > 0:
            out.append(x)
    return out


def _profile(name, x, gamma):
    """The best log-likelihood with the offset ``gamma``."""
    w, n = x - gamma, len(x)
    mean, log = w.mean(), np.log(w).mean()
    if name == "InverseGaussian":
        rate = np.mean(1.0 / w) - 1.0 / mean
        return -0.5 * n * (np.log(2 * np.pi * rate) + 1.0 + 3.0 * log)
    D = np.log(mean) - log
    k = brentq(lambda k: np.log(k) - digamma(k) - D, 0.4 / D, 1.1 / D)
    rate = k / mean
    return n * (k * np.log(rate) - gammaln(k) + (k - 1) * log - k)


@pytest.mark.parametrize("name", ["Gamma", "InverseGaussian"])
def test_the_peaks_are_those_of_a_scan(name):
    settled = 0
    for x in _samples(1, 60):
        found = formula_peak(getattr(surv, name), surv.SurpyvalData(x))
        if found is None:
            continue
        settled += 1
        wide, first = np.ptp(x), x.min()
        gaps = np.geomspace(60 * wide, 1e-6 * wide, 400)
        values = np.array([_profile(name, x, first - gap) for gap in gaps])
        rises = np.diff(values)
        rises = np.sign(rises)[np.abs(rises) > 1e-9]
        peaks = int(np.sum((rises[:-1] > 0) & (rises[1:] < 0)))
        if not found.peaks:
            assert peaks == 0
        elif gaps[-2] < first - found.gamma < gaps[1]:
            assert peaks == found.peaks
            best = _profile(name, x, found.gamma)
            near = np.argmin(np.abs(np.log(gaps / (first - found.gamma))))
            assert best >= values[near] - 1e-9
            if found.highest:
                assert best >= values.max() - 1e-9
            by_package = -getattr(surv, name)._neg_ll_func(
                surv.SurpyvalData(x), *found.params, found.gamma, 0.0, 1.0
            )
            assert by_package == pytest.approx(best, abs=1e-8)
    assert settled >= 50


@pytest.mark.parametrize("gamma", [False, True])
def test_the_bounds_on_a_cell_hold_inside_it(gamma):
    rng = np.random.default_rng(4)
    for x in _samples(9, 12):
        dist = surv.Gamma if gamma else surv.InverseGaussian
        ages = formula._ages_of(dist, surv.SurpyvalData(x))[0]
        f = formula._Slope(ages, gamma)
        low = 0.9 * rng.random(30)
        high = low + 0.08 * rng.random(30)
        bend = f.bend(low, high)
        for part in np.linspace(0.01, 0.99, 6):
            s, step = low + part * (high - low), 1e-3 * (high - low)
            slope = (f.at(s + step)[0] - f.at(s - step)[0]) / (2.0 * step)
            slack = 1e-6 * (1.0 + np.abs(slope))
            assert np.all(slope >= bend[0] - slack)
            assert np.all(slope <= bend[1] + slack)


def test_the_gammas_sign_in_fifty_digits():
    """``J`` has the sign of the likelihood's own slope in the offset."""
    mp = pytest.importorskip("mpmath")
    x = [mp.mpf(v) for v in (3, 4, 4.5, 5, 7, 11)]
    ages, mean, unit = formula._ages_of(
        surv.Gamma, surv.SurpyvalData([3, 4, 4.5, 5, 7, 11])
    )
    f = formula._Slope(ages, True)
    with mp.workdps(50):
        for s in (0.05, 0.3, 0.6, 0.9, 0.99):
            offset = mp.mpf(mean) - mp.mpf(unit) / mp.mpf(s)
            w = [v - offset for v in x]
            A = sum(w) / 6
            H = 6 / sum(1 / v for v in w)
            D = mp.log(A) - sum(mp.log(v) for v in w) / 6
            k = mp.findroot(
                lambda k: mp.log(k) - mp.digamma(k) - D, 0.7 / float(D)
            )
            slope = k / A - (k - 1) / H
            J = f.at(np.array([s]))[0][0]
            assert np.sign(J) == int(mp.sign(slope))
            t = 1 - H / A
            u = mp.mpf(unit) / unit * s
            exact = (D - (mp.log(1 / t) - mp.digamma(1 / t))) / u**2
            assert J == pytest.approx(float(exact), abs=1e-12)


def test_the_slope_of_the_shape_gap():
    """``L'`` is between ``1/12 - t^2 / 40`` and ``1/12``."""
    mp = pytest.importorskip("mpmath")
    with mp.workdps(30):
        for t in (0.001, 0.1, 0.4, 0.7, 0.99):
            slope = mp.diff(
                lambda t: (mp.log(1 / t) - mp.digamma(1 / t)) / t, t
            )
            assert 1 / mp.mpf(12) - mp.mpf(t) ** 2 / 40 <= slope
            assert slope <= 1 / mp.mpf(12)


def test_an_inverse_gaussian_is_verified_or_refused():
    verified = refused = 0
    for x in _samples(2, 40):
        found = formula_peak(surv.InverseGaussian, surv.SurpyvalData(x))
        if found is None:
            continue
        try:
            model = surv.InverseGaussian.fit(x, offset=True)
        except NoFiniteMaximumError:
            refused += 1
            assert not found.highest
            continue
        verified += 1
        assert found.highest and model.maximum == "verified"
        assert model.maximum_gap <= 1e-6
        best = _profile("InverseGaussian", x, found.gamma)
        assert -model._neg_ll >= best - 1e-6
    assert verified >= 20 and refused >= 3


def test_a_gamma_far_out_reaches_its_peak():
    """Next to no skewness: the peak is far out, where the search stops."""
    x = np.array([-1.5, -1.0, -0.5, -0.1, 0.1, 0.5, 1.0, 1.503]) + 10.0
    found = formula_peak(surv.Gamma, surv.SurpyvalData(x))
    assert found.peaks == 1 and found.gamma < -200
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = surv.Gamma.fit(x, offset=True)
    best = _profile("Gamma", x, found.gamma)
    assert -model._neg_ll == pytest.approx(best, abs=1e-7)
    assert model.maximum == "local maximum"


def test_what_is_not_covered():
    running = surv.SurpyvalData([1, 2, 3, 4.0], c=[0, 0, 1, 0])
    assert formula_peak(surv.Gamma, running) is None
    assert formula_peak(surv.Weibull, surv.SurpyvalData([1, 2, 4.0])) is None
    # Half of the failures at the first age: no upper limit there
    many = surv.SurpyvalData([1, 1, 2, 4.0])
    assert formula_peak(surv.InverseGaussian, many) is None
