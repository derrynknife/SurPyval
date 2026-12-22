"""A constant among the covariates of an ExponentialAH (#2049).

The baseline's hazard is a constant too, so the likelihood is level along
their difference and the search for a likelihood-ratio bound can stop
short: every such bound says so. The number is left as it is.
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


@pytest.mark.parametrize("name", CALLS)
def test_a_constant_column_is_named_once(name):
    model = fit([Z, np.ones(40)])
    told = said(CALLS[name], model, [0.5, 1.0], method="lr")
    assert len(told) == 1
    assert "the column of 'coef_1' is constant" in told[0]
    assert "bound_check" in told[0]
    assert said(CALLS[name], model, [0.5, 1.0]) == []  # Wald


def test_an_indicator_for_every_group():
    model = fit([GROUP, 1 - GROUP])
    told = said(CALLS["cb"], model, [1.0, 0.0], method="lr")
    assert len(told) == 1
    assert "some covariate columns add up to a constant" in told[0]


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
