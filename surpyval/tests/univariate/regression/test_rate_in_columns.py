"""A constant among the covariates of an ExponentialAH (#2049).

The baseline's hazard is a constant too, so the column is aliased, as in
the other regressions, wherever the fit without it is the same fit. Where
it is not (the hazard at ``Z = 0`` would be negative) the column is kept,
and every likelihood-ratio bound says that it can stop short.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from scipy.stats import chi2

import surpyval as sp
from surpyval.tests._helpers import quietly

RNG = np.random.default_rng(2)
Z = RNG.normal(size=40)
X = RNG.exponential(10, 40).round(2) + 0.01
GROUP = (np.arange(40) % 2).astype(float)
CALLS = {
    "param_cb": lambda m, row, **kw: m.param_cb("coef_0", **kw),
    "cb": lambda m, row, **kw: m.cb(10.0, row, **kw),
    "quantile_cb": lambda m, row, **kw: m.quantile_cb(0.5, row, **kw),
}


def fit(columns, model=sp.ExponentialAH, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(X, np.column_stack(columns), **kwargs)


def said(call, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call(*args, **kwargs)
    return [str(w.message) for w in caught if "can be short" in str(w.message)]


def far_from_0():
    """200 lives whose hazard, a line in a covariate from 5 to 10, is
    below 0 at 0: only the constant's coefficient can take it there."""
    rng = np.random.default_rng(1)
    z = rng.uniform(5, 10, 200)
    return rng.exponential(1 / (0.002 + 0.02 * (z - 5))), z


@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize(
    "columns",
    [[Z, np.ones(40)], [Z, np.full(40, 250.0)], [GROUP, 1 - GROUP]],
    ids=["an intercept", "a constant", "an indicator for every group"],
)
def test_a_constant_is_aliased(columns, center):
    with pytest.warns(UserWarning, match=r"Covariate column\(s\) 1 of Z"):
        model = sp.ExponentialAH.fit(
            X, np.column_stack(columns), center=center
        )
    ref = fit(columns[:1], center=center)
    np.testing.assert_array_equal(model.aliased, [1])
    # (one search is about the means and the other about 0, so they stop a
    # little apart: a small part of a standard error)
    apart = np.abs(model.params[:2] - ref.params)
    assert np.all(apart < 1e-5 * ref.standard_errors())
    assert np.isnan(model.params[2])
    np.testing.assert_allclose(model.neg_ll(), ref.neg_ll(), rtol=1e-12)
    row = [0.5, columns[1][0]]
    for call in CALLS.values():
        assert said(call, model, row, method="lr") == []
        for alpha_ci in (0.2, 0.01):
            asked = {"alpha_ci": alpha_ci, "method": "lr"}
            np.testing.assert_allclose(
                call(model, row, **asked),
                call(ref, row[:1], **asked),
                rtol=1e-6,
                atol=1e-9,
            )


def one_side_of_0():
    """40 lives, 85% of them seen to fail, with a covariate from 2 to 12:
    the region reaches a hazard below 0 at 0, though the fit does not."""
    r = np.random.default_rng([2049, 6])
    z = r.uniform(0, 10, 40) + 2
    x = r.exponential(1 / (0.02 + 0.01 * z))
    end = np.quantile(x, 0.85)
    return np.minimum(x, end), z, (x > end).astype(int)


@pytest.fixture(scope="module")
def cut_off():
    x, z, c = one_side_of_0()
    columns = np.column_stack([z, np.ones(40)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            sp.ExponentialAH.fit(x, columns, c=c),
            sp.ExponentialAH.fit(x, columns, c=c, center=True),
            sp.ExponentialAH.fit(x, z, c=c),
        )


def _drop(beta):
    """Twice the drop in the log-likelihood with the coefficient held at
    ``beta``, the hazard above 0 at every row and no more asked of it at 0."""
    x, z, c = one_side_of_0()
    seen = c == 0

    def neg_ll(low, beta):
        h = low + beta * (z - z.min())
        return np.sum(h * x) - np.sum(np.log(h[seen]))

    def best(beta):
        least = max(0.0, -beta * np.ptp(z))
        return minimize_scalar(
            lambda low: neg_ll(low, beta),
            bounds=(least + 1e-12, least + 1.0),
            method="bounded",
            options={"xatol": 1e-12},
        ).fun

    low = minimize_scalar(
        best, bounds=(0.0, 0.05), method="bounded", options={"xatol": 1e-10}
    )
    return 2 * (best(beta) - low.fun)


def test_a_rate_of_0_does_not_cut_the_region_off(cut_off):
    model, centred, without = cut_off
    np.testing.assert_array_equal(model.aliased, [1])
    assert model.params[0] > 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = model.param_cb("coef_0", method="lr")
    for end in got:
        np.testing.assert_allclose(_drop(end), chi2.ppf(0.95, 1), rtol=1e-4)
    # (without the column the rate at 0 is a rate, and ends the interval)
    assert without.param_cb("coef_0", method="lr")[1] < 0.9 * got[1]
    row, calls = [3.0, 1.0], (
        lambda m, **kw: m.param_cb("coef_0", **kw),
        lambda m, **kw: m.cb([5.0, 20.0], row, **kw),
        lambda m, **kw: m.cb(5.0, row, on="hf", **kw),
        lambda m, **kw: m.quantile_cb(0.5, row, **kw),
        lambda m, **kw: m.mean_cb(row, **kw),
    )
    for call in calls:
        for asked in ({"method": "lr"}, {"method": "wald"}):
            np.testing.assert_allclose(
                quietly(call, model, **asked),
                quietly(call, centred, **asked),
                rtol=1e-6,
            )
    # the rate itself is a rate, and stops at 0
    assert model.param_cb("failure_rate", method="lr")[0] == 0.0


def test_bound_check_refits_about_the_means(cut_off):
    model, centred, without = cut_off
    old = float(without.param_cb("coef_0", method="lr")[1])
    check = model.bound_check("coef_0", method="lr", values=[old])
    ref = centred.bound_check("coef_0", method="lr", values=[old])
    assert check.status == ref.status
    assert "past" not in check.status and "short" not in check.status
    np.testing.assert_allclose(check.drop, ref.drop, rtol=1e-6)
    # The end it had without the column is inside the region
    assert check.drop[-1] < 0.9 * check.expected
    for on, at in (("sf", [5.0]), ("quantile", [0.5]), ("mean", [])):
        got = model.bound_check(*at, on=on, Z=[3.0, 1.0], method="lr")
        assert got.status == ["agrees", "agrees"], on


def test_a_constant_the_fit_needs_is_kept():
    x, z = far_from_0()
    model = sp.ExponentialAH.fit(x, np.column_stack([z, np.ones(200)]))
    without = sp.ExponentialAH.fit(x, z)
    assert model.aliased.size == 0
    assert model.neg_ll() < without.neg_ll() - 50
    told = said(CALLS["cb"], model, [7.0, 1.0], method="lr")
    assert len(told) == 1
    assert "the column of 'coef_1' is constant" in told[0]
    assert "bound_check" in told[0]
    # About the means the rate is the mean hazard: nothing is needed there
    with pytest.warns(UserWarning, match=r"Covariate column\(s\) 1 of Z"):
        centred = sp.ExponentialAH.fit(
            x, np.column_stack([z, np.ones(200)]), center=True
        )
    np.testing.assert_array_equal(centred.aliased, [1])
    np.testing.assert_allclose(centred.neg_ll(), model.neg_ll(), rtol=1e-9)


def test_groups_that_add_up_to_a_constant_the_fit_needs():
    x, z = far_from_0()
    group = (np.arange(200) % 2).astype(float)
    model = sp.ExponentialAH.fit(x, np.column_stack([z, group, 1 - group]))
    assert model.aliased.size == 0
    told = said(CALLS["cb"], model, [7.0, 1.0, 0.0], method="lr")
    assert len(told) == 1
    assert "some covariate columns add up to a constant" in told[0]


def test_a_held_rate_does_not_take_in_a_constant():
    model = fit([Z, np.ones(40)], fixed={"failure_rate": 0.05})
    assert model.aliased.size == 0
    assert model.params[2] == pytest.approx(0.0503, abs=1e-3)


@pytest.mark.parametrize(
    "model, row",
    [
        (lambda: fit([Z]), [0.5]),
        (lambda: fit([Z, GROUP]), [0.5, 1.0]),
        # (held, the column no longer competes with the rate)
        (lambda: fit([Z, np.ones(40)], fixed={"coef_1": 0.01}), [0.5, 1.0]),
        # (proportional hazards: the fit drops the column itself)
        (lambda: fit([Z, np.ones(40)], sp.ExponentialPH), [0.5, 1.0]),
    ],
    ids=["no constant", "one group", "held", "proportional hazards"],
)
def test_silent_where_nothing_competes_with_the_rate(model, row):
    assert said(CALLS["cb"], model(), row, method="lr") == []
