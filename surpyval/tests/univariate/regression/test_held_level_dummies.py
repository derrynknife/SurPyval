"""An indicator for every group, with the baseline's level held.

With the level free the indicators add up to what it does, and the last is
aliased. With the level held at a value (``fixed=``) nothing stands in for a
constant: each indicator says how far its group is from that value, all are
determined, and together they do what the level did. So the fit has the
likelihood of the one with the level free, wherever the level is held; until
0.36 the last was dropped all the same, and the likelihood fell short.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

import surpyval as sp
from surpyval.univariate.regression._fit_skeleton import ORIGIN_MAPS
from surpyval.univariate.regression.kinds import (
    ACCELERATED_FAILURE_TIME,
    PROPORTIONAL_HAZARD,
    PROPORTIONAL_ODDS,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError

MAKERS = {
    PROPORTIONAL_HAZARD: sp.PH,
    ACCELERATED_FAILURE_TIME: sp.AFT,
    PROPORTIONAL_ODDS: sp.PO,
}
FAMILIES = [
    pytest.param(kind, law, at, id=f"{law}-{kind}-{at}")
    for (kind, law), (moved, _) in ORIGIN_MAPS.items()
    for at in moved
    if law
    in (
        "Weibull",
        "Exponential",
        "Gompertz",
        "Gumbel",
        "LogLogistic",
        "Gamma",
        "LogNormal",
        "Normal",
        "Logistic",
        "InverseGaussian",
    )
]


def _groups(seed=20261226, n=120):
    rng = np.random.default_rng(seed)
    group = np.repeat([0, 1, 2], n // 3)
    life = 10 * rng.weibull(1.6, n) * np.exp(np.array([0, 0.4, -0.3])[group])
    end = np.quantile(life, 0.8)
    x, c = np.minimum(life, end), (life > end).astype(int)
    return x, c, np.eye(3)[group], group


def _fit(fitter, x, Z, **kw):
    """The fit, and what it warned of columns that cannot be estimated."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = fitter.fit(x, Z, **kw)
    said = [str(w.message) for w in caught]
    return model, [s for s in said if "cannot be estimated" in s]


@pytest.mark.parametrize("kind, law, at", FAMILIES)
def test_every_group_has_its_coefficient(kind, law, at):
    x, c, D, _ = _groups()
    fitter = MAKERS[kind](getattr(sp, law))
    free, said = _fit(fitter, x, D, c=c)
    assert len(said) == 1 and np.isnan(free.params[-1])
    name = list(free.parameter_names)[at]
    value = 0.8 * float(free.params[at])
    held, said = _fit(fitter, x, D, c=c, fixed={name: value})
    assert said == []
    assert np.all(np.isfinite(held.params))
    assert held.params[at] == value
    assert held.neg_ll() == pytest.approx(free.neg_ll(), abs=1e-6)
    # with one dropped the level is that group's, and it is not where the
    # data have it
    dropped, _ = _fit(fitter, x, D[:, :2], c=c, fixed={name: value})
    assert dropped.neg_ll() > held.neg_ll() + 1e-3
    for row in np.eye(3):
        np.testing.assert_allclose(
            held.sf([3.0, 8.0], row), free.sf([3.0, 8.0], row), atol=1e-4
        )


def test_a_value_held_is_given_back_as_it_was():
    # The search is on another scale, and one in some of these came back
    # with another last digit
    x, c, D, _ = _groups()
    for value in np.random.default_rng(1).uniform(0.001, 0.9, 40):
        held, _ = _fit(
            sp.ExponentialPH, x, D, c=c, fixed={"failure_rate": value}
        )
        assert held.params[0] == held.dist_params[0] == value


def test_a_fit_of_ones_own():
    # Exponential proportional hazards: each group's rate is its failures
    # over its time, so the coefficients are closed
    x, c, D, group = _groups()
    held, _ = _fit(sp.ExponentialPH, x, D, c=c, fixed={"failure_rate": 0.05})
    d, t = np.bincount(group, c == 0), np.bincount(group, x)
    np.testing.assert_allclose(
        held.params[1:], np.log(d / t / 0.05), rtol=0, atol=1e-5
    )
    best = -np.sum(d * np.log(d / t) - d)
    assert held.neg_ll() == pytest.approx(best, abs=1e-8)
    # and a Weibull, searched here
    fit, _ = _fit(sp.WeibullAFT, x, D, c=c, fixed={"alpha": 5.0})

    def neg_ll(v):
        # (a coefficient above 0 makes lives shorter)
        beta, z = np.exp(v[0]), np.log(x / 5.0) + v[1:][group]
        return -np.sum((c == 0) * (v[0] - np.log(x) + beta * z)) + np.sum(
            np.exp(beta * z)
        )

    mine = minimize(neg_ll, np.zeros(4), method="BFGS", options={"gtol": 1e-7})
    assert fit.neg_ll() == pytest.approx(mine.fun, abs=1e-7)
    np.testing.assert_allclose(fit.params[2:], mine.x[1:], atol=1e-4)
    # its bounds are those of a determined coefficient
    for method in ("wald", "lr"):
        low, high = fit.param_cb("coef_2", method=method)
        assert low < fit.params[4] < high


def test_what_stays_as_it_was():
    x, c, D, _ = _groups()
    # A shape held takes in no constant, and the scale still does
    held, said = _fit(sp.WeibullAFT, x, D, c=c, fixed={"beta": 1.5})
    assert len(said) == 1 and np.isnan(held.params[-1])
    # At the covariates' means the columns add up to 0, whatever is held
    held, said = _fit(
        sp.WeibullAFT, x, D, c=c, fixed={"alpha": 7}, center=True
    )
    assert len(said) == 1 and np.isnan(held.params[-1])
    # Columns that repeat each other or are all 0 say nothing, held or not
    Z = np.column_stack([D[:, 0], D[:, 0], 0 * x, D[:, 1:]])
    held, said = _fit(sp.WeibullPH, x, Z, c=c, fixed={"alpha": 7.0})
    assert len(said) == 1
    assert (
        np.isnan(held.params[2:]).tolist() == [False, True, True] + [False] * 2
    )


def test_a_constant_column_is_the_level_held():
    x, c, D, _ = _groups()
    free, _ = _fit(sp.WeibullPH, x, D[:, 1:], c=c)
    ones = np.column_stack([np.ones(x.size), D[:, 1:]])
    held, said = _fit(sp.WeibullPH, x, ones, c=c, fixed={"alpha": 4.0})
    assert said == [] and held.neg_ll() == pytest.approx(
        free.neg_ll(), abs=1e-7
    )


def test_a_group_without_a_failure_is_refused():
    x, c, D, group = _groups()
    c = np.where(group == 2, 1, c)
    for kw in ({}, {"fixed": {"alpha": 7.0}}):
        with pytest.raises(NoFiniteMaximumError):
            _fit(sp.WeibullAFT, x, D, c=c, **kw)


@pytest.mark.parametrize("held", ["alpha", "beta"])
def test_a_distributional_regression(held):
    # both parameters with the indicators, one of them held
    x, c, D, _ = _groups()
    fitter = sp.Distributional(sp.Weibull)
    on = {"covariates": {"alpha": [0, 1, 2], "beta": [0, 1, 2]}}
    free, said = _fit(fitter, x, D, c=c, **on)
    assert len(said) == 1 and np.isnan(free.params).sum() == 2
    fit, said = _fit(fitter, x, D, c=c, fixed={held: 3.0}, **on)
    assert len(said) == 1
    names = np.array(list(fit.parameter_names))
    other = "beta" if held == "alpha" else "alpha"
    assert names[np.isnan(fit.params)].tolist() == [f"{other}_coef_2"]
    assert fit.neg_ll() == pytest.approx(free.neg_ll(), abs=1e-6)


def test_a_cure_regression():
    x, c, D, group = _groups()
    n = np.where(c == 1, 2, 1)
    fitter = sp.MixtureCure(sp.Weibull)
    on = {"covariates": {"alpha": [0, 1, 2]}}
    free, _ = _fit(fitter, x, D, c=c, n=n, **on)
    fit, said = _fit(fitter, x, D, c=c, n=n, fixed={"alpha": 5.0}, **on)
    assert said == [] and np.all(np.isfinite(fit.params))
    assert fit.neg_ll() == pytest.approx(free.neg_ll(), abs=1e-6)


@pytest.mark.parametrize(
    "life, constant",
    [("GeneralLogLinear", "c"), ("DualPower", "c"), ("DualExponential", "c")],
)
def test_an_accelerated_life_model(life, constant):
    # Two stresses whose terms add up to a constant
    rng = np.random.default_rng(20261227)
    first = np.repeat([1.0, 2.0, 4.0], 30)
    second = {"DualPower": 4.0 / first}.get(life, 5.0 - first)
    if life == "DualExponential":
        second = 1.0 / (1.5 - 1.0 / first)
    Z = np.column_stack([first, second])
    x = 40 * rng.weibull(2.0, 90) / first
    fitter = sp.AcceleratedLife(sp.Weibull, getattr(sp.life_models, life))
    free, said = _fit(fitter, x, Z)
    assert len(said) == 1 and np.isnan(free.params).sum() == 1
    value = 0.7 * free.params[list(free.parameter_names).index(constant)]
    fit, said = _fit(fitter, x, Z, fixed={constant: value})
    assert said == [] and np.all(np.isfinite(fit.params))
    assert fit.neg_ll() == pytest.approx(free.neg_ll(), abs=1e-6)


def test_covariates_that_change_over_time():
    x, c, D, _ = _groups()
    i = np.arange(x.size)
    rows = {
        "i": np.r_[i, i],
        "xl": np.r_[0 * x, x / 2],
        "xr": np.r_[x / 2, x],
        "c": np.r_[np.ones(x.size, int), c],
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        once = sp.WeibullAFT.fit(x, D, c=c, fixed={"alpha": 5.0})
        fit = sp.WeibullAFT.fit_tvc(
            rows["i"],
            rows["xl"],
            rows["xr"],
            rows["c"],
            np.r_[D, D],
            fixed={"alpha": 5.0},
        )
    assert np.all(np.isfinite(fit.params))
    np.testing.assert_allclose(fit.params, once.params, atol=1e-3)


def test_additive_hazards_with_the_rate_held():
    # the hazard is the rate plus each group's own
    x, c, D, group = _groups()
    fit, said = _fit(sp.ExponentialAH, x, D, c=c, fixed={"failure_rate": 0.05})
    d, t = np.bincount(group, c == 0), np.bincount(group, x)
    assert said == []
    np.testing.assert_allclose(fit.params[1:], d / t - 0.05, rtol=0, atol=1e-5)
