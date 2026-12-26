"""A peak proven beside a mixture's fit (``_mixture_peak``)."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

import surpyval as surv
from surpyval.univariate.parametric import _mixture_peak as peaks
from surpyval.univariate.parametric._mixture_peak import (
    better_than_one_law,
    peak_beside,
)

NAMES = [
    "Weibull",
    "LogNormal",
    "LogLogistic",
    "Normal",
    "Logistic",
    "Gumbel",
    "GumbelLEV",
]


def _sample(seed, n=60):
    rng = np.random.default_rng(seed)
    first = rng.random(n) < 0.5
    x = np.where(first, rng.weibull(2, n) * 4, 20 + rng.weibull(3, n) * 12)
    u = rng.random(n)
    return x, np.where(u < 0.2, 1, np.where(u < 0.3, -1, 0))


@pytest.mark.parametrize("name", NAMES)
def test_there_is_a_peak_beside_the_fit(name):
    x, c = _sample(5)
    dist = getattr(surv, name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = surv.MixtureModel(dist, 2).fit(x, c=c)
    assert model.maximum == "local maximum"
    peak = peak_beside(dist, model.data, model.w, model.params)
    assert peak.short_by <= 1e-6 and peak.within < 1e-2
    top = -model.neg_ll_of(peak.w, peak.params)
    assert top >= model.log_likelihood - 1e-9

    # Nothing beside it is higher
    def neg_ll(v):
        w = np.array([1.0, np.exp(v[0])]) * [peak.w[0], peak.w[1]]
        params = peak.params + v[1:].reshape(2, 2) * np.abs(peak.params)
        return float(model.neg_ll_of(w / w.sum(), params))

    rng = np.random.default_rng(1)
    for size in (1e-4, 1e-3, 1e-2):
        for step in rng.normal(size=(40, 5)) * size:
            assert -neg_ll(step) <= top + peak.short_by + 1e-10
    found = minimize(neg_ll, np.full(5, 1e-3), method="Nelder-Mead")
    assert -found.fun <= top + peak.short_by + 1e-9
    assert better_than_one_law(dist, model.data, model.neg_ll())


def test_nothing_is_said_where_there_is_no_peak():
    x, c = _sample(5)
    data = surv.SurpyvalData(x, c=c)
    # Far from any, and with two parts that are one
    assert (
        peak_beside(surv.Normal, data, [0.5, 0.5], [[10.0, 5.0]] * 2) is None
    )
    assert peak_beside(surv.Gamma, data, [0.5, 0.5], [[1, 1], [2, 2]]) is None
    late = surv.SurpyvalData(x, c=c, tl=np.zeros(x.size) + 1e-3 * x.min())
    at = ([0.5, 0.5], [[4.0, 2.0], [30.0, 6.0]])
    assert peak_beside(surv.Weibull, data, *at) is not None
    assert peak_beside(surv.Weibull, late, *at) is None


def test_the_bounds_on_the_derivatives():
    z = np.linspace(-9.0, 5.0, 281)
    step = 1e-4
    for law in ("smallest", "largest", "normal", "logistic"):
        for kind in (0, 1, -1):
            of = np.full(z.size, kind)
            ahead, here, behind = (
                peaks._derivatives(law, of, z + s) for s in (step, 0.0, -step)
            )
            for i in (0, 1):
                by_step = (ahead[i] - behind[i]) / (2 * step)
                np.testing.assert_allclose(
                    here[i + 1], by_step, atol=1e-5, rtol=1e-5
                )
            third = (ahead[2] - behind[2]) / (2 * step)
            bounds = peaks._bounds(law, of, z - 0.05, z + 0.05)
            for size, bound in zip((here[1], here[2], third), bounds):
                assert np.all(np.abs(size) <= bound * (1 + 1e-6) + 1e-6)


def test_a_single_law_is_not_beaten_by_itself():
    x = np.array([3.0, 5, 6, 7, 8, 9, 11])
    data = surv.SurpyvalData(x)
    one = surv.Normal.fit(data)
    assert better_than_one_law(surv.Normal, data, one.neg_ll()) is False


def test_two_equal_parts_are_no_better_than_the_one_law():
    """They are that law, whatever the rounding of the two likelihoods."""
    rng = np.random.default_rng(9)
    for i in range(12):
        dist = getattr(surv, NAMES[i % len(NAMES)])
        x = rng.weibull(2, 25) * 9 + 1
        one = dist.fit(x)
        model = surv.MixtureModel(dist, 2)
        model.data, model._truncated = surv.SurpyvalData(x), False
        twice = np.array([one.params, one.params], dtype=float)
        same = float(model.neg_ll_of(np.array([0.3, 0.7]), twice))
        assert not better_than_one_law(dist, model.data, same)
        assert not better_than_one_law(dist, model.data, same - 1e-9)
