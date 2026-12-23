"""A constant among the covariates of an ExponentialAH (#2049).

The baseline's hazard is a constant too, so the column is aliased, as in
the other regressions, wherever the fit without it is the same fit. Where
it is not (the hazard at ``Z = 0`` would be negative) the column is kept,
and every likelihood-ratio bound says that it can stop short.
"""

import warnings

import numpy as np
import pytest

import surpyval as sp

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
    np.testing.assert_allclose(model.params[:2], ref.params, rtol=1e-8)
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
