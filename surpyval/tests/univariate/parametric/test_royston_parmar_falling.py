"""A Royston-Parmar fit is a survival distribution or is refused.

The likelihood takes the log of the spline's slope at the failures only,
so nothing in it stops the best curve from falling between them, and the
survival function from rising. Such a fit was returned as if it were one.
"""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric import royston_parmar as rp
from surpyval.univariate.parametric.royston_parmar import (
    FallingCurveError,
    falling_curve_allowed,
    falls,
)

SCALES = ("hazard", "odds", "normal")


def _two_groups():
    """Eight early failures and eight late ones, nothing between."""
    rng = np.random.default_rng(0)
    return np.r_[rng.weibull(1.5, 8) * 2, 60 + rng.weibull(2, 8) * 10]


def _rises(model):
    """Whether ``sf`` rises anywhere on a fine grid of the whole line,
    beyond rounding."""
    lx = np.linspace(model.knots[0] - 2, model.knots[-1] + 2, 20001)
    s = model.sf(np.exp(lx))
    return bool(np.any(np.diff(s) > 1e-12))


@pytest.mark.parametrize("scale", SCALES)
def test_a_curve_that_would_rise_is_refused(scale):
    x = _two_groups()
    with pytest.raises(ValueError, match="not a survival distribution") as e:
        sp.RoystonParmar.fit(x, df=4, scale=scale)
    message = str(e.value)
    assert "smaller df" in message and "decrease at time 18" in message
    # The rule is the truth: that point's survival does rise
    with falling_curve_allowed():
        model = sp.RoystonParmar.fit(x, df=4, scale=scale)
    assert _rises(model) and model.maximum == "unverified"
    # What it advises works
    assert not _rises(sp.RoystonParmar.fit(x, df=1, scale=scale))


def test_given_knots_are_told_to_move():
    x = _two_groups()
    knots = np.quantile(np.log(x), np.linspace(0, 1, 5))
    with pytest.raises(FallingCurveError, match="fewer or other knots"):
        sp.RoystonParmar.fit(x, knots=knots)


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("df", [3, 4, 5])
def test_the_refusal_is_the_curve_on_a_grid(df, scale):
    """Every fit against its survival on a grid of 20,001 times."""
    refused = 0
    for seed in range(12):
        rng = np.random.default_rng([11, seed])
        x = 10 * rng.weibull(1.5, 12)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with falling_curve_allowed():
                model = sp.RoystonParmar.fit(x, df=df, scale=scale)
            try:
                fit = sp.RoystonParmar.fit(x, df=df, scale=scale)
            except FallingCurveError:
                refused += 1
                assert falls(model.knots, model.params) is not None
                assert _rises(model)
                continue
        assert not _rises(fit)
        if falls(model.knots, model.params) is None:
            # An ordinary fit is the one it was, to the last digit
            np.testing.assert_array_equal(fit.params, model.params)
            assert fit.maximum == model.maximum
    assert refused < 12


def test_no_rising_point_is_as_good_as_the_refused_one():
    """The refusal is of the best point, not of a search that stopped
    short: the best curve that does not fall fits worse. On complete data
    the likelihood is concave, so this is so of every such point."""
    x = _two_groups()
    for scale in SCALES:
        with falling_curve_allowed():
            model = sp.RoystonParmar.fit(x, df=4, scale=scale)
        best = rp._best_rising(model._objective, model.knots, model.params)
        assert falls(model.knots, best.x) is None
        assert best.fun > model._neg_ll + 0.1


def test_a_search_that_stopped_short_is_not_refused(monkeypatch):
    """Where a point that does not fall is at least as good, it is the
    fit."""
    rng = np.random.default_rng(4)
    x = 10 * rng.weibull(1.5, 40)
    good = sp.RoystonParmar.fit(x, df=3)
    fallen = np.array([-3.0, 1.2, -3.0, 6.0])
    assert falls(good.knots, fallen) is not None
    real, calls = rp.minimize, []

    def stops_short(fun, start, **kwargs):
        found = real(fun, start, **kwargs)
        calls.append(1)
        if len(calls) <= 2:  # (the fit's own two searches)
            found.x = fallen
            found.fun = float(fun(good.params)) + 5.0
        return found

    monkeypatch.setattr(rp, "minimize", stops_short)
    model = sp.RoystonParmar.fit(x, df=3)
    assert len(calls) > 2 and falls(model.knots, model.params) is None
    np.testing.assert_allclose(model.params, good.params, rtol=1e-4)


def test_with_params_and_the_fit_have_one_rule():
    rng = np.random.default_rng(1)
    model = sp.RoystonParmar.fit(10 * rng.weibull(1.5, 60), df=3)
    seen = set()
    for _ in range(200):
        g = model.params + rng.normal(size=4) * [0.1, 0.8, 1.0, 1.0]
        fallen = falls(model.knots, g) is not None
        seen.add(fallen)
        if fallen:
            with pytest.raises(ValueError, match="not a survival distrib"):
                model.with_params(g)
        else:
            assert not _rises(model.with_params(g))
    assert seen == {True, False}


@pytest.mark.parametrize("method", ["bootstrap", "bca"])
def test_a_bootstrap_counts_the_refused_resamples(method):
    rng = np.random.default_rng([20261225, 15, 3])
    model = sp.RoystonParmar.fit(10 * rng.weibull(1.5, 15), df=3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bounds = model.cb(
            [5.0, 10.0], method=method, n_boot=200, random_state=1
        )
    assert np.isfinite(bounds).all()
    ours = [w for w in caught if "FallingCurveError" in str(w.message)]
    assert len(ours) == 1
    # one cause, whatever the time and slope of each
    assert str(ours[0].message).count("raised FallingCurveError") == 1


# -- with covariates --------------------------------------------------------
@pytest.mark.parametrize("scale", ["hazard", "odds"])
def test_a_regression_on_a_falling_baseline_is_refused(scale):
    x = _two_groups()
    Z = np.tile([0.0, 1.0], 8).reshape(-1, 1)
    fitter = sp.RoystonParmarRegression(df=4, scale=scale)
    with pytest.raises(ValueError, match="not a survival distribution"):
        fitter.fit(x, Z)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="not a survival distribution"):
            fitter.fit(x, Z, penalizer=0.1)
        with pytest.raises(ValueError, match="fewer or other knots"):
            knots = np.quantile(np.log(x), np.linspace(0, 1, 5))
            sp.RoystonParmarRegression(scale=scale, knots=knots).fit(x, Z)


@pytest.mark.parametrize("scale", ["hazard", "odds"])
def test_a_regressions_curves_fall_at_every_covariate(scale):
    """The covariates shift the spline and leave its slope: the baseline's
    check is every row's."""
    kept = 0
    for seed in range(8):
        rng = np.random.default_rng([12, seed])
        Z = rng.normal(size=(20, 1))
        x = 10 * rng.weibull(1.5, 20) * np.exp(-0.5 * Z[:, 0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = sp.RoystonParmarRegression(df=4, scale=scale).fit(x, Z)
            except FallingCurveError:
                continue
        kept += 1
        grid = np.geomspace(x.min() / 5, x.max() * 5, 5001)
        for z in (-3.0, 0.0, 3.0):
            assert np.all(np.diff(model.sf(grid, [[z]])) <= 1e-12)
    assert kept


def test_a_baseline_that_falls_alone_can_be_a_start():
    """The regression's search starts from the spline without covariates,
    which is not refused there: with the covariate that explains the two
    groups the baseline need not fall."""
    rng = np.random.default_rng(0)
    group = np.repeat([0.0, 1.0], 8)
    x = _two_groups()
    with pytest.raises(FallingCurveError):
        sp.RoystonParmar.fit(x, df=3)
    x = np.r_[x[:8], 60 + rng.weibull(2, 8) * 10]
    x[7], x[8] = 58.0, 1.5  # (they overlap, so the effect is finite)
    knots = np.log([x.min(), 10.0, x.max()])
    model = sp.RoystonParmarRegression(knots=knots).fit(x, group[:, None])
    assert falls(knots, model.dist_params) is None


def test_the_bayesian_fit_still_starts_from_it():
    """Its posterior is on the survival curves alone, so data whose best
    curve falls can have one, or its own refusal: never the fit's."""
    refused = 0
    for seed in range(12):
        rng = np.random.default_rng([11, seed])
        x = 10 * rng.weibull(1.5, 12)
        try:
            sp.RoystonParmar.fit(x, df=4)
            continue
        except FallingCurveError:
            refused += 1
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sp.RoystonParmar.fit_bayes(x, df=4)
        except ValueError as error:
            assert "that fits these data best" not in str(error)
    assert refused
