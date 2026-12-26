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
            slope = (f.at(s + step).mid - f.at(s - step).mid) / (2.0 * step)
            slack = 1e-6 * (1.0 + np.abs(slope))
            assert np.all(slope >= bend.lo - slack)
            assert np.all(slope <= bend.hi + slack)


#: Ages of ordinary sizes, and others a small share of their mean apart
_CLOSE = [
    [3.0, 4.0, 4.5, 5.0, 7.0, 11.0],
    [100.0, 100.0 + 1e-9, 100.0 + 3e-7, 101.0, 105.0, 130.0],
    [1e6, 1e6 + 1e-6, 1e6 + 2e-3, 1e6 + 1.0, 1e6 + 2.0, 1e6 + 9.0],
    [1.0, 1.0 + 2.0**-52, 1.0 + 2.0**-40, 2.0, 3.0, 7.0],
]


@pytest.mark.parametrize("x", _CLOSE)
def test_the_ranges_hold_the_exact_numbers(x):
    """In 80 digits, up to next to the first age. The Gamma's ``J`` has the
    sign of the likelihood's own slope in the offset."""
    mp = pytest.importorskip("mpmath")
    data = surv.SurpyvalData(x)
    gamma = formula._Slope(formula._ages_of(surv.Gamma, data)[0], True)
    other = formula._Slope(gamma.ages, False)
    with mp.workdps(80):
        exact = [mp.mpf(v) - mp.mpf(x[0]) for v in x]
        unit = sum(exact) / 6
        d = [v / unit - 1 for v in exact]
        for s_ in (0.05, 0.3, 0.6, 0.9, 0.99, 1 - 2.0**-20, 1 - 2.0**-44):
            s = mp.mpf(s_)
            w = [1 + s * v for v in d]
            C = sum(v * v / u for v, u in zip(d, w)) / 6
            C1 = -sum(v**3 / u**2 for v, u in zip(d, w)) / 6
            D = -sum(mp.log(u) for u in w) / 6
            t = s * s * C / (1 + s * s * C)
            J = (D - mp.log(1 / t) + mp.digamma(1 / t)) / s**2
            K = 3 * s * C / 2 - C1 / (2 * C)
            for f, value in ((gamma, J), (other, K)):
                found = f.at(np.array([s_]))
                assert found.lo[0] <= value <= found.hi[0]
                width = found.hi[0] - found.lo[0]
                assert width <= 1e-8 * (1.0 + abs(value))
            # The height of the InverseGaussian's profile
            height = formula._height_at(gamma.ages, s_, False)
            P = 3 * D / 2 - mp.log(C) / 2
            assert height.lo[0] <= P <= height.hi[0]
            # The slope in the offset, at the best rate and shape
            ages = [u / s for u in w]
            A, H = sum(ages) / 6, 6 / sum(1 / v for v in ages)
            k = mp.findroot(
                lambda k, D=D: mp.log(k) - mp.digamma(k) - D,
                (0.5 / D, 1 / D),
                solver="anderson",
            )
            height = formula._height_at(gamma.ages, s_, True)
            P = k * mp.log(k) - k - mp.loggamma(k) - (k - 1) * D + mp.log(s)
            assert height.lo[0] <= P <= height.hi[0]
            assert height.hi[0] - height.lo[0] <= 1e-9 * (1 + abs(P))
            assert mp.sign(k / A - (k - 1) / H) == mp.sign(J)


def test_a_first_age_shared_but_for_the_last_digits():
    """The count of peaks holds for ages as near as can be told apart, or
    nothing is said."""
    rng = np.random.default_rng(6)
    for gap in (1e-3, 1e-6, 1e-9, 1e-12):
        x = np.r_[10.0, 10.0 * (1 + gap), 10 + rng.weibull(1.5, 12) * 6]
        for name in ("Gamma", "InverseGaussian"):
            found = formula_peak(getattr(surv, name), surv.SurpyvalData(x))
            if found is None or found.gamma is None:
                continue
            best = _profile(name, x, found.gamma)
            for step in (0.999, 1.001):
                beside = 10.0 - (10.0 - found.gamma) * step
                assert _profile(name, x, beside) <= best + 1e-9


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


@pytest.mark.parametrize("name", ["Gamma", "InverseGaussian"])
def test_how_far_a_fit_is_from_the_peak(name):
    dist = getattr(surv, name)
    x = 10 + np.random.default_rng(2).weibull(1.8, 300) * 7
    data = surv.SurpyvalData(x)
    found = formula_peak(dist, data)

    def value(params):
        return -dist._neg_ll_func(data, *params, found.gamma, 0.0, 1.0)

    top = value(found.params)
    assert top <= found.ceiling <= top + 1e-7
    for off in (1.0, 1 + 1e-5, 1 + 1e-3):
        given = np.asarray(found.params) * [1.0, off]
        short = formula.short_of_the_peak(dist, data, found.gamma, given)
        assert top - value(given) - 1e-9 <= short
        assert short <= top - value(given) + 1e-6
    # Not next to the first failure, where a Gamma's is higher
    near = float(x.min()) - 1e-12
    assert formula.short_of_the_peak(dist, data, near, found.params) is None
