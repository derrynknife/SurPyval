"""A likelihood-ratio bound on a parameter has no end where, on data that are
all truncated on one side, the law runs off towards an exponential one that the
level allows (``_lr_tails``). The walk used to stop at a number on the way, a
different one from release to release, with no warning."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

import surpyval as sp
from surpyval.univariate.parametric._lr_tails import tail_limit_nlls

LIVES = [0.00805, 0.00611, 0.012, 0.0129, 0.00683, 0.00949]
ENTRY = 0.0050915


def _limits(model):
    return tail_limit_nlls(
        lambda p: model.dist._neg_ll_func(model.surv_data, *p, 0.0, 0.0, 1.0),
        model.params,
        model.surv_data,
        model.dist,
    )


def test_a_normal_after_an_entry_time_has_no_upper_sigma():
    """It ended at 446.1 in 0.36 and at 1015.6 later; twice the fall of the
    log-likelihood stays below 1.898 as sigma grows, where 3.84 is needed."""
    model = sp.Normal.fit(LIVES, tl=ENTRY)
    low, high = model.param_cb("sigma", method="lr")
    assert high == np.inf
    np.testing.assert_allclose(low, 0.0016466754, rtol=1e-6)
    low, high = model.param_cb("mu", method="lr")
    assert low == -np.inf
    np.testing.assert_allclose(high, 0.0113818915, rtol=1e-6)
    # The limit in closed form: the exponential law of the time since entry
    since = np.asarray(LIVES) - ENTRY
    closed = 6 + 6 * np.log(since.mean())
    limits = _limits(model)
    assert set(limits) == {(0, -1.0), (1, 1.0)}
    np.testing.assert_allclose(list(limits.values()), closed, rtol=1e-12)
    # ... and members come as near to it as one likes
    k = 1 / since.mean()
    near = [
        2 * (-model.log_likelihood_at([-k * s * s, s]) - closed)
        for s in (0.1, 1.0)
    ]
    assert abs(near[1]) < 0.1 * abs(near[0]) < 0.01


@pytest.mark.parametrize("censored", [False, True])
def test_a_level_that_the_limit_is_outside_of_still_has_an_end(censored):
    c = [0, 0, 1, 0, 0, 0] if censored else None
    model = sp.Normal.fit(LIVES, c=c, tl=ENTRY)
    fall = 2 * (_limits(model)[(1, 1.0)] + model.log_likelihood)
    assert 0.5 < fall < 2.7
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        high = [
            model.param_cb("sigma", alpha_ci=a, method="lr")[1]
            for a in (0.5, 0.05)
        ]
    assert high[1] == np.inf
    assert np.isfinite(high[0])
    at = model.params.copy()

    def fall_at(sigma):
        best = minimize_scalar(
            lambda mu: -model.log_likelihood_at([mu, sigma]),
            bounds=(at[0] - 60 * sigma**2 / at[1], at[0] + 5 * at[1]),
            method="bounded",
            options={"xatol": 1e-12},
        )
        return 2 * (best.fun + model.log_likelihood)

    np.testing.assert_allclose(fall_at(high[0]), 0.45493642, rtol=1e-4)


@pytest.mark.parametrize(
    "name, first, second",
    [
        ("LogNormal", (-np.inf, None), (None, np.inf)),
        ("Gumbel", (-np.inf, None), (None, np.inf)),
        ("GumbelLEV", (-np.inf, None), (None, None)),
        ("Logistic", (-np.inf, None), (None, None)),
        ("LogLogistic", (0.0, None), (None, None)),
    ],
)
def test_the_sides_that_run_off(name, first, second):
    model = getattr(sp, name).fit(LIVES, tl=ENTRY)
    for parameter, ends in zip(model.dist.param_map, (first, second)):
        bound = model.param_cb(parameter, method="lr")
        for value, end in zip(bound, ends):
            if end is None:
                assert np.isfinite(value) and value != 0
            else:
                assert value == end


@pytest.mark.parametrize("name", ["Normal", "GumbelLEV", "Gumbel", "Logistic"])
def test_exit_times_are_entry_times_the_other_way_round(name):
    """The law of ``-x``: a Gumbel's is the GumbelLEV."""
    mirror = {"GumbelLEV": "Gumbel", "Gumbel": "GumbelLEV"}.get(name, name)
    x = np.asarray(LIVES)
    c = [0, 0, 1, 0, 0, 2]
    pairs = [[a, a] if k != 2 else [a, a + 0.002] for a, k in zip(x, c)]
    left = getattr(sp, name).fit(x=pairs, c=c, tl=ENTRY)
    turned = [[-b, -a] for a, b in pairs]
    right = getattr(sp, mirror).fit(x=turned, c=[0, 0, -1, 0, 0, 2], tr=-ENTRY)
    a, b = _limits(left), _limits(right)
    assert {(i, d if i else -d) for i, d in a} == set(b)
    np.testing.assert_allclose(
        sorted(a.values()), sorted(b.values()), rtol=1e-9
    )


def test_no_limit_without_a_window_for_every_unit():
    entry = [ENTRY] * 5 + [-np.inf]
    assert _limits(sp.Normal.fit(LIVES, tl=entry)) == {}
    assert _limits(sp.Normal.fit(LIVES)) == {}


def test_the_fit_is_as_it_was():
    """The limit is asked for the bounds alone, not by the fit."""
    model = sp.Normal.fit(LIVES, tl=ENTRY)
    assert model.maximum == "verified"
    assert not hasattr(model.dist, "_lr_limit_nlls")
