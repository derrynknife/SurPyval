"""An offset fit on lives entered late is at the higher of its two peaks
(#2043).

Lives seen only because they lasted to ``t`` count by their survival past
``t``, which is 1 once the offset is beyond ``t``. The likelihood has a kink
there and can have a peak on each side of it. A fit stopped at the lower one
and said that it was verified (a fifth of 377 Weibull fits to evenly spaced
lives with a shape near 1), or it ran off, past a peak that beats the limit.

The likelihoods here are the tests' own.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from scipy.special import gammaincc, gammaln
from scipy.stats import chi2

import surpyval as sp


def _entered_at_one_time():
    """Six samples of near-Weibull lives past 100, seen from one age on."""
    rng = np.random.default_rng(77)
    out = []
    for _ in range(6):
        n, shape = int(rng.integers(60, 200)), rng.uniform(1.1, 1.8)
        u = (np.arange(n) + 0.5) / n
        x = np.round(100 + 60 * (-np.log1p(-u)) ** (1 / shape), 2)
        t = round(100 + rng.uniform(3, 14), 1)
        out.append((x[x > t], t))
    return out


SAMPLES = _entered_at_one_time()


def _fit(dist, x, **how):
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        model = dist.fit(x, offset=True, **how)
    return model, [str(w.message) for w in said]


def _neg_ll(x, t, gap, beta, died=slice(None)):
    """A Weibull's, at its best scale for the shape ``beta`` and an offset
    ``gap`` below the first of ``x``."""
    z = x - x.min() + gap
    before = max(t - x.min() + gap, 0.0) ** beta
    n = z[died].size
    rate = n / np.sum(z**beta - before)
    log_f = np.log(beta * rate) + (beta - 1) * np.log(z[died])
    return n - np.sum(log_f)


def _best_shape(x, t, gap):
    found = minimize_scalar(
        lambda b: _neg_ll(x, t, gap, b),
        bounds=(0.3, 12.0),
        method="bounded",
        options={"xatol": 1e-10},
    )
    return found.fun


def _peak(x, t, low, high):
    """The least negative log-likelihood with the gap in ``(low, high)``."""
    found = minimize_scalar(
        lambda g: _best_shape(x, t, np.exp(g)),
        bounds=(np.log(low), np.log(high)),
        method="bounded",
        options={"xatol": 1e-9},
    )
    return found.fun, float(np.exp(found.x))


@pytest.mark.parametrize("which, apart", [(1, 0.3536), (3, 0.2400)])
def test_the_higher_of_two_peaks_is_the_fit(which, apart):
    x, t = SAMPLES[which]
    gap = x.min() - t
    before, _ = _peak(x, t, gap, 60.0)
    past, at = _peak(x, t, 0.05 * gap, gap)
    assert 2 * (before - past) == pytest.approx(apart, abs=1e-3)
    model, said = _fit(sp.Weibull, x, tl=t)
    assert model.maximum == "local maximum" and not said
    assert model.neg_ll() == pytest.approx(past, abs=1e-6)
    assert x.min() - model.gamma == pytest.approx(at, rel=1e-3)


@pytest.mark.parametrize("which", [0, 2, 4, 5])
def test_the_other_samples_have_no_higher_one(which):
    x, t = SAMPLES[which]
    model, said = _fit(sp.Weibull, x, tl=t)
    assert model.maximum == "local maximum" and not said
    gaps = np.geomspace(1e-3 * (x.min() - t), 100.0, 60)
    least = min(_best_shape(x, t, gap) for gap in gaps)
    assert model.neg_ll() <= least + 1e-6


def _deviance(x, t, model, name, value):
    """The least deviance with ``name`` at ``value``, on gaps from the
    height before the first failure out."""
    gaps = np.geomspace(1e-9, 1e4, 400)

    def at(gap):
        if name == "beta":
            return _neg_ll(x, t, gap, value)

        def scale_at(beta):
            z = (x - x.min() + gap) / value
            before = (max(t - x.min() + gap, 0.0) / value) ** beta
            log_f = np.log(beta / value) + (beta - 1) * np.log(z)
            return -np.sum(log_f - z**beta + before)

        return minimize_scalar(
            scale_at,
            bounds=(1.0, 9.0),
            method="bounded",
            options={"xatol": 1e-10},
        ).fun

    k = int(np.argmin([at(gap) for gap in gaps]))
    found = minimize_scalar(
        lambda g: at(np.exp(g)),
        bounds=np.log(gaps[[max(k - 1, 0), min(k + 1, 399)]]),
        method="bounded",
        options={"xatol": 1e-10},
    )
    return 2 * (found.fun - model.neg_ll())


@pytest.mark.parametrize("which, levels", [(1, (0.05, 0.02)), (3, (0.06,))])
def test_the_bounds_about_it_are_right(which, levels):
    # About the lower peak the walk of a bound took the higher for the way up
    # to where the likelihood is unbounded: alpha had no lower end at 95%,
    # and 45.96 at 98%
    x, t = SAMPLES[which]
    model, _ = _fit(sp.Weibull, x, tl=t)
    ends = []
    for level in levels:
        crit = chi2.ppf(1 - level, 1)
        for name in ("alpha", "beta"):
            low, high = model.param_cb(name, alpha_ci=level, method="lr")
            assert high == np.inf
            deviance = _deviance(x, t, model, name, low)
            assert deviance == pytest.approx(crit, abs=2e-3)
            ends.append(low)
    if which == 1:
        assert ends[2] < ends[0] < model.alpha
        assert ends[3] < ends[1] < model.beta


def test_a_peak_past_the_entry_time_beats_the_limit():
    # The search ran off before the entry time, towards the Normal that a
    # Gamma tends to, and the fit said that the data have no maximum
    r = np.random.default_rng([2043, 1212, 61])
    n, shape = r.choice([20, 40, 80, 160]), r.uniform(1.05, 3.0)
    offset = r.choice([0.0, 50.0, 100.0])
    x = offset + r.standard_gamma(shape, 6 * n) * (60.0 / shape)
    x = np.round(x, 2)
    x = x[x > 63.2][:n]
    model, said = _fit(sp.Gamma, x, tl=63.2)
    assert model.maximum == "local maximum" and not said
    assert 63.2 < model.gamma < x.min()

    def neg_ll(shape, rate, offset):
        z = x - offset
        log_f = shape * np.log(rate) + (shape - 1) * np.log(z) - rate * z
        seen = gammaincc(shape, rate * max(63.2 - offset, 0.0))
        return -np.sum(log_f - gammaln(shape) - np.log(seen))

    here = neg_ll(*model.params, model.gamma)
    assert here == pytest.approx(model.neg_ll(), abs=1e-6)
    normal = sp.Normal.fit(x, tl=63.2)
    assert here < 387.2791 < normal.neg_ll() - 0.2


def test_the_higher_peak_can_be_the_one_before_the_entry_time():
    # The fit stood 0.18 before the first failure, 0.454 below the other in
    # deviance, with a hump next to the entry time between the two
    r = np.random.default_rng([2043, 1212, 1164])
    n, shape = r.choice([20, 40, 80, 160]), r.uniform(1.05, 3.0)
    offset = r.choice([0.0, 50.0, 100.0])
    x = offset + 60 * (-np.log1p(-r.uniform(size=6 * n))) ** (1 / shape)
    x = np.round(x, 2)
    x = x[x > 77.7][:n]
    died = x < 145.32
    x = np.minimum(x, 145.32)
    model, said = _fit(sp.Weibull, x, c=(~died).astype(int), tl=77.7)
    assert model.maximum == "local maximum" and not said

    def best(gap):
        return minimize_scalar(
            lambda b: _neg_ll(x, 77.7, gap, b, died),
            bounds=(0.3, 12.0),
            method="bounded",
            options={"xatol": 1e-10},
        ).fun

    assert 2 * (best(0.1834) - model.neg_ll()) == pytest.approx(
        0.4539, abs=1e-3
    )
    least = min(best(gap) for gap in np.geomspace(1e-3, 1000.0, 200))
    assert model.neg_ll() <= least + 1e-6
    assert model.gamma == pytest.approx(43.43, abs=0.02)


def test_the_others_are_held_or_fitted_as_asked():
    x, t = SAMPLES[1]
    free, _ = _fit(sp.Weibull, x, tl=t)
    held, _ = _fit(sp.Weibull, x, tl=t, fixed={"beta": float(free.beta)})
    assert held.gamma == pytest.approx(free.gamma, rel=1e-6)
    assert held.beta == free.beta
    zeros = np.r_[x, np.zeros(9)]
    seen = np.r_[np.full(x.size, t), np.full(9, -np.inf)]
    model, _ = _fit(sp.Weibull, zeros, tl=seen, zi=True)
    assert model.gamma == pytest.approx(free.gamma, abs=1e-3)


def test_it_is_looked_for_only_where_there_is_an_entry_time(monkeypatch):
    from surpyval.univariate.parametric.fitters import _offset_peaks

    x, t = SAMPLES[1]
    count = [0]
    search = _offset_peaks.held_minimum

    def counted(*args, **kwargs):
        count[0] += 1
        return search(*args, **kwargs)

    monkeypatch.setattr(_offset_peaks, "held_minimum", counted)
    _fit(sp.Weibull, x)
    _fit(sp.Weibull, x[1:], tl=np.r_[np.full(x.size - 2, -np.inf), x[1]])
    assert count[0] == 0
    _fit(sp.Weibull, x, tl=t)
    assert count[0] > 0
