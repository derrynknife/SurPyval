"""A Beta4 whose support runs off, at the gamma that it tends to (#2043).

As an end of its support runs off with the shape there, a Beta4 tends to a
gamma distribution from the other end. On data that a gamma describes the
likelihood rises all the way out, and a search stopped on the way: where,
by up to 0.17 in log-likelihood, hung on the processor, and some of the
stops said "verified"."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import gamma, norm

import surpyval as sp
from surpyval.univariate.parametric.distributions import beta4
from surpyval.univariate.parametric.distributions._beta4_limits import (
    FarLimit,
    _reflected,
    best_member,
    far_limits,
    rounding,
)
from surpyval.utils.no_maximum import PASSED_CHECKS, state_of_checks


def _left_censored():
    """The sample the fault was first seen on."""
    rng = np.random.default_rng([2037, 88])
    p, q = rng.uniform(1.2, 6, 2)
    x = rng.beta(p, q, int(rng.choice([40, 60, 100, 200])))
    low = np.quantile(x, 0.15)
    return {"x": np.maximum(x, low), "c": np.where(x < low, -1, 0)}


def _gamma_lives():
    # The quantiles of a gamma of shape 3, with a tail a little longer
    y = gamma.ppf((np.arange(1, 81) - 0.5) / 80, 3.0, scale=2.0)
    return 10 + y * (1 + 0.07 * y)


def _fitted(**data):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = sp.Beta4.fit(**data)
    return model, [str(w.message) for w in caught]


def _best_gamma(x, c, sign):
    """The least negative log-likelihood of ``e + sign * G``, ``G`` a gamma,
    of failures and left-censored times (scipy's, apart from the
    package's)."""
    exact, below = x[c == 0], x[c == -1]
    first = np.min(sign * exact)

    def neg_ll(v):
        end = first - np.exp(v[0])
        shape, scale = np.exp(v[1]), np.exp(v[2])
        out = gamma.logpdf(sign * exact - end, shape, scale=scale).sum()
        tail = gamma.logcdf if sign > 0 else gamma.logsf
        return -out - tail(sign * below - end, shape, scale=scale).sum()

    spread = np.log(np.std(x))
    return min(
        minimize(
            neg_ll,
            [np.log(gap) + spread, np.log(k), spread - 0.5 * np.log(k)],
            method="Nelder-Mead",
            options={"xatol": 1e-9, "fatol": 1e-10, "maxiter": 6000},
        ).fun
        for gap, k in ((0.1, 2.0), (0.5, 4.0), (2.0, 15.0))
    )


def test_a_default_fit_is_not_short_of_the_gamma_it_runs_off_to():
    data = _left_censored()
    model, said = _fitted(**data)
    limit = _best_gamma(data["x"], data["c"], -1)
    assert -limit == pytest.approx(15.76122, abs=1e-5)
    # (0.045 below it on some processors, at an a of -2.4)
    assert model.neg_ll() == pytest.approx(limit, rel=0, abs=5e-3)
    assert model.params[2] < -100
    assert model.maximum == "no finite maximum"
    (text,) = said
    assert "as alpha (" in text and ", a (-" in text and "run on" in text
    assert "a gamma distribution reflected, which ends at b" in text


def test_nor_is_one_whose_upper_end_runs_off():
    x = _gamma_lives()
    model, said = _fitted(x=x)
    limit = _best_gamma(x, np.zeros(80), 1)
    assert model.neg_ll() == pytest.approx(limit, rel=0, abs=5e-3)
    assert model.maximum == "no finite maximum"
    assert "fit surpyval.Gamma with offset=True instead" in said[0]
    # which is that limit
    other = sp.Gamma.fit(x, offset=True)
    assert other.neg_ll() == pytest.approx(limit, rel=0, abs=1e-5)
    assert model.params[2] == pytest.approx(other.gamma, abs=0.05)


def test_nor_is_one_whose_ends_both_run_off():
    # More than normal: nothing with an end fits as well
    x = norm.ppf((np.arange(1, 201) - 0.5) / 200)
    x = x * (1 + 0.02 * x**2)
    model, said = _fitted(x=x)
    n, var = x.size, np.var(x)
    limit = 0.5 * n * (np.log(2 * np.pi * var) + 1)
    assert model.neg_ll() == pytest.approx(limit, rel=0, abs=5e-3)
    assert model.maximum == "no finite maximum"
    assert "fit surpyval.Normal instead" in said[0]


def test_a_maximum_by_the_data_is_not_compared(monkeypatch):
    def never(data):
        raise AssertionError("compared with the limits")

    monkeypatch.setattr(beta4, "far_limits", never)
    x = np.random.default_rng([33, 9]).beta(4, 6, 100)
    model, said = _fitted(x=x)
    # (a peak of its own: "local maximum", as the likelihood has no limit)
    assert state_of_checks(model) in PASSED_CHECKS and said == []
    # Nor is a fit with something held, whose limits are others
    sp.Beta4.fit(_gamma_lives(), fixed={"a": 9.0})


def test_one_run_onto_an_observation_is_left_there():
    model, said = _fitted(x=np.r_[0.0, 0.01, np.linspace(0.02, 1.0, 20) ** 4])
    assert model.maximum == "no finite maximum"
    assert "a shape below 1 makes the density infinite" in said[0]


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("shape", [0.7, 3.0, 900.0, 1e6])
def test_a_member_has_the_limits_mean_and_variance(side, shape):
    limit = FarLimit(0.0, side, 2.0, shape, 0.5)
    for far in (10.0, 1e6):
        alpha, beta, a, b = limit.member(far)
        assert (a if side > 0 else b) == 2.0
        assert (beta if side > 0 else alpha) == far
        both = alpha + beta
        mean = a + (b - a) * alpha / both
        variance = (b - a) ** 2 * alpha * beta / (both**2 * (both + 1))
        np.testing.assert_allclose(mean - 2.0, side * shape * 0.5, rtol=1e-6)
        np.testing.assert_allclose(variance, shape * 0.25, rtol=1e-6)


@pytest.mark.parametrize("n, scale", [(60, 1.0), (300, 40.0), (5000, 1.0)])
@pytest.mark.parametrize("sign", [1, -1])
def test_the_member_next_to_a_limit_is_as_likely(n, scale, sign):
    # To a few thousandths, whatever the size of the sample
    y = gamma.ppf((np.arange(1, n + 1) - 0.5) / n, 3.0, scale=2.0)
    data = sp.SurpyvalData(x=sign * scale * (10 + y * (1 + 0.07 * y)))
    limit = far_limits(data)[0]
    assert limit.side == sign
    member = limit.next_to(n)
    short = sp.Beta4._neg_ll_func(data, *member, 0.0, 0.0, 1.0) - limit.neg_ll
    assert 0 < short < 5e-3


@pytest.mark.parametrize("kind", ["failures", "censored", "cells", "window"])
def test_the_limits_are_the_best_gammas(kind):
    rng = np.random.default_rng([294, 1])
    x = np.round(5 + rng.gamma(3, 1.0, 150), 3)
    data = {
        "failures": {"x": x},
        "censored": {"x": np.minimum(x, 9), "c": (x > 9).astype(int)},
        "cells": {"xl": np.floor(x), "xr": np.floor(x) + 1},
        "window": {"x": x[x > 7], "tl": 7.0},
    }[kind]
    data = sp.SurpyvalData(**data)
    mirrored = {1: data, -1: _reflected(data)}
    limits = far_limits(data)
    assert limits == sorted(limits) and len(limits) > 0
    for limit in limits:
        # No gamma beside it is more likely
        seen, start = mirrored[limit.side], limit.side * limit.end

        def neg_ll(shape, scale, start):
            return sp.Gamma._neg_ll_func(
                seen, shape, 1.0 / scale, start, 0.0, 1.0
            )

        at = np.array([limit.shape, limit.scale, start])
        assert neg_ll(*at) == pytest.approx(limit.neg_ll, abs=1e-9)
        if limit.shape < 1e5:
            for j, step in enumerate((1e-3, 1e-3, 1e-3 * abs(start))):
                for way in (-1, 1):
                    beside = at.copy()
                    beside[j] += way * step * (at[j] if j < 2 else 1.0)
                    assert neg_ll(*beside) > limit.neg_ll - 1e-6


def test_a_limit_with_a_member_above_it_is_not_the_highest():
    # Lives with a real upper end: a member is more likely than the gamma
    x = 1 - gamma.ppf((np.arange(1, 81) - 0.5) / 80, 2.0) / 10
    x = np.sort(np.r_[x[x > 0.35], 0.35, 0.36, 0.37])
    data = sp.SurpyvalData(x=x)

    def neg_ll(params):
        with np.errstate(all="ignore"):
            return float(sp.Beta4._neg_ll_func(data, *params, 0.0, 0.0, 1.0))

    limit = far_limits(data)[0]
    member = best_member(neg_ll, limit)
    assert member is not None and neg_ll(member) < limit.neg_ll
    # and with none of them a gamma's lives
    data = sp.SurpyvalData(x=_gamma_lives())
    assert best_member(neg_ll, far_limits(data)[0]) is None


def test_an_end_off_the_data_is_not_on_an_observation():
    # The support is 2e6 wide, and its upper end 0.026 above the largest
    # observation, with a shape of 2.8 there: that was "on" it, to half the
    # digits of the support, and every bound was refused
    data = _left_censored()
    model, _ = _fitted(**data, init=[2.3e7, 2.789, -2.2e6, 0.995687])
    assert model.params[2] < -1e6
    assert model.params[3] - data["x"].max() == pytest.approx(0.0264, abs=1e-3)
    assert model._no_maximum() is None
    # Not refused: with no finite maximum the Wald bound is nan, and the
    # warning names the likelihood-ratio one (which takes 90 s here)
    with pytest.warns(UserWarning, match="Use method='lr'"):
        assert np.isnan(model.quantile_cb(0.5)).all()
    # An end on its observation, or one with a shape below 1, still is
    seen, x = model.surv_data, data["x"]
    for beta, b in ((2.8, x.max() + 1e-10), (0.9, x.max() + 0.02)):
        why, _ = sp.Beta4._no_maximum(seen, [2e7, beta, -2.2e6, b], set())
        assert "on the largest observation" in why


def test_a_member_better_by_its_rounding_is_not_better():
    # The two ends that a search came to, by the processor. At 60 digits
    # both are 6e-8 below the limit; one was computed as 3e-8 above it, and
    # the fit then said "not proven", with Wald bounds.
    limit = far_limits(sp.SurpyvalData(**_left_censored()))[0].neg_ll
    exact = -15.761222900
    assert limit == pytest.approx(-15.761222959, abs=2e-9) and limit < exact
    for params, computed in (
        ([23060311.387, 2.78896880, -2194213.785, 0.99568557], -15.7612229554),
        ([23060306.685, 2.78896817, -2194214.214, 0.99568563], -15.7612229913),
    ):
        wrong = rounding(params, 40)
        assert abs(computed - exact) < wrong
        assert not computed < limit - wrong
        # and it is nothing at the shapes that a fit has
        assert rounding([50.0, 3.0, *params[2:]], 1000) < 1e-9
