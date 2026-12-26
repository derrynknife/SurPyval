"""What ``_covering.maximum_of`` says of fitted models: whether there is a
maximum and whether the fit is it, with truncation that ``maximum`` cannot
say it of."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.regression import Eyring, Linear, Power
from surpyval.univariate.regression._covering import maximum_of

INF = np.inf


def fit(model, x, Z, c, tl, tr):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(
            x, Z=np.array(Z), c=c, tl=np.array(tl), tr=np.array(tr)
        )


def log_likelihood(model, params):
    return -float(model.model.neg_ll(model.data, *params))


def test_a_fit_at_the_lower_of_two_peaks():
    # the covariate's effect has the other sign at the higher one
    model = fit(
        sp.WeibullPH,
        [24.0, [4.9, 9.3], 15.9, 12.0, 4.8, 14.4, 2.2],
        [0.6, -1.5, -0.2, -0.5, -1.9, 0.5, -1.9],
        [0, 2, 1, 1, 0, -1, 0],
        [-INF, 3.0, 11.3, -INF, -INF, -INF, -INF],
        [60.7, 11.8, INF, 18.4, 10.5, 17.7, 4.0],
    )
    found = maximum_of(model)
    assert found.exists
    # (whichever of the two the fit stops at)
    best = model.params if found.verified else found.params
    np.testing.assert_allclose(best, [19.8608, 3.8975, -2.7332], rtol=1e-4)
    lower = [83.78436174, 2.14649934, 4.54693936]
    assert log_likelihood(model, best) - log_likelihood(
        model, lower
    ) == pytest.approx(0.68237, abs=1e-4)


def test_a_likelihood_that_only_rises():
    x = [21.2, [17.7, 35.6], 4.4, 5.9, 7.9, 7.4, 2.6, [3.2, 4.6], 2.8]
    model = fit(
        sp.LogisticPO,
        x,
        [0.7, 0.3, -1.7, -1.1, -0.5, 0.1, -0.6, -1.1, -1.2],
        [0, 2, 1, -1, 0, 0, 0, 2, 1],
        [7.4, 9.9, -INF, 2.7, 2.9, 5.3, 2.5, 3.0, 1.1],
        [32.8, INF, INF, 8.4, 17.2, INF, INF, INF, INF],
    )
    found = maximum_of(model)
    assert found.exists is False and found.verified is False
    # so further out it is higher still, or level to rounding
    out = np.array(model.params)
    out[[0, 2]] *= 3
    assert log_likelihood(model, out) > log_likelihood(model, model.params) - (
        1e-9
    )


def data(seed, positive=False, units=16):
    """Ages near 10, windows of every sort and rows of every sort."""
    rng = np.random.default_rng([seed, 41])
    Z = np.round(rng.normal(size=(units, 1)), 1)
    if positive:
        Z = np.round(np.exp(0.5 * Z), 2) + 0.5
    x = 10 * np.exp(0.4 * Z[:, 0] + 0.5 * rng.normal(size=units))
    late, ends = rng.random(units) < 0.7, rng.random(units) < 0.6
    tl = np.where(late, x * rng.uniform(0.3, 0.95, units), -INF)
    tr = np.where(ends, x * rng.uniform(1.05, 3, units), INF)
    c = rng.choice([0, 1, -1, 2], units, p=[0.55, 0.25, 0.1, 0.1])
    low = np.where(late, (x + tl) / 2, 0.6 * x)
    high = np.where(ends, (x + np.where(ends, tr, x)) / 2, 1.4 * x)
    rows = [
        [a, b] if k == 2 else b if k == -1 else y
        for y, a, b, k in zip(x, low, high, c)
    ]
    return rows, Z, c, tl, tr


MODELS = {
    "WeibullPH": sp.WeibullPH,
    "WeibullAFT": sp.WeibullAFT,
    "GumbelPH": sp.GumbelPH,
    "ExponentialPH": sp.ExponentialPH,
    "ExponentialAFT": sp.ExponentialAFT,
    "LogNormalAFT": sp.LogNormalAFT,
    "AFT(LogLogistic)": sp.AFT(sp.LogLogistic),
    "LogisticPO": sp.LogisticPO,
    "PO(LogLogistic)": sp.PO(sp.LogLogistic),
    "Weibull, Power": sp.AcceleratedLife(sp.Weibull, Power),
    "Weibull, Eyring": sp.AcceleratedLife(sp.Weibull, Eyring),
    "LogNormal, Power": sp.AcceleratedLife(sp.LogNormal, Power),
    "Normal, Linear": sp.AcceleratedLife(sp.Normal, Linear),
    "Exponential, Power": sp.AcceleratedLife(sp.Exponential, Power),
}


@pytest.mark.parametrize("name", MODELS)
def test_each_family_is_proven(name):
    model = fit(MODELS[name], *data(5, positive="," in name))
    found = maximum_of(model)
    assert found.exists, found
    if found.verified:
        assert found.gap <= 1e-6
    elif found.params is not None:
        there = log_likelihood(model, found.params)
        assert there + model.neg_ll() == pytest.approx(
            found.higher_by, abs=1e-6
        )


def test_an_aliased_column_is_left_out():
    x, Z, c, tl, tr = data(5)
    model = fit(sp.WeibullPH, x, np.column_stack([Z, 2 * Z + 1]), c, tl, tr)
    assert np.isnan(model.params[3])
    assert maximum_of(model).exists


@pytest.mark.parametrize(
    "model, options, why",
    [
        (sp.WeibullPO, {}, "not linear"),
        (sp.WeibullPH, {"fixed": {"beta": 1.5}}, "is held"),
    ],
)
def test_what_is_not_covered_says_why(model, options, why):
    x, Z, c, tl, tr = data(5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = model.fit(x, Z=Z, c=c, tl=tl, tr=tr, **options)
    found = maximum_of(fitted)
    assert found.exists is None and found.verified is None
    assert why in found.why


def test_work_that_runs_out_says_so():
    found = maximum_of(fit(sp.LogisticPO, *data(5)), work=1000)
    assert found.exists is None and "ran out" in found.why
