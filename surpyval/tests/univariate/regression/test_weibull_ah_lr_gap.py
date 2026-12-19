"""WeibullAH refuses its likelihood-ratio bounds, a documented gap.

An additive hazards model on a Weibull baseline has a likelihood-ratio
region that can hold a second optimum at a large shape; the search can
stop at the first, short of the region's extreme with no warning (on the
conformance fixture a 95% upper bound on the hazard at x = 2, Z = [0, 1.8]
was 0.144041 where a point inside the region gives 0.156251, 7.8% short).
Until the search reaches it, ``method='lr'`` on every bound of such a fit
is refused (maintainer, 19 Dec 2026), naming the argument, the reason and
the bounds to use instead, which are checked to run on the same fit.
"""

import re
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests._helpers import fresh_conformance_fit

ROW = np.array([[0.0, 1.8]])


@pytest.fixture(scope="module")
def model():
    return fresh_conformance_fit("WeibullAH")


def _cb(on):
    def call(m, k):
        return m.cb(2.0, ROW, on=on, **k)

    return call


def _param_cb(name):
    def call(m, k):
        return m.param_cb(name, **k)

    return call


CALLS = {
    **{f"cb[{on}]": ("cb", _cb(on)) for on in ("sf", "ff", "Hf", "hf", "df")},
    **{
        f"param_cb[{name}]": ("param_cb", _param_cb(name))
        for name in ("alpha", "beta", "coef_0", "coef_1")
    },
    "quantile_cb": ("quantile_cb", lambda m, k: m.quantile_cb(0.5, ROW, **k)),
    "mean_cb": ("mean_cb", lambda m, k: m.mean_cb(ROW, **k)),
    "rmst_cb": ("rmst_cb", lambda m, k: m.rmst_cb(8.0, ROW, **k)),
    "cs_cb": ("cs_cb", lambda m, k: m.cs_cb(2.0, 4.0, ROW, **k)),
    "cb_tvc": (
        "cb_tvc",
        lambda m, k: m.cb_tvc([2.0, 4.0], [[0.0, 1.8], [0.0, 1.0]], **k),
    ),
}


def _check_refusal(message, name, given="lr"):
    # the argument and what it was given
    assert message.startswith("'method' must be one of 'wald', 'bootstrap'")
    assert f"got {given!r}" in message
    # why
    assert f"WeibullAH.{name} has no likelihood-ratio bound" in message
    assert "a second optimum, at a large Weibull shape" in message
    assert "the search can stop at the first" in message
    assert "7.8% short" in message
    # what to use instead
    use = message.split("Use ", 1)[1]
    for method in ("bootstrap", "bca", "wald"):
        assert f"method='{method}'" in use
    assert not re.search(r"#\d", message), message


@pytest.mark.parametrize("call", sorted(CALLS))
def test_every_likelihood_ratio_bound_is_refused(model, call):
    name, bound = CALLS[call]
    with pytest.raises(ValueError) as refusal:
        bound(model, {"method": "lr"})
    _check_refusal(str(refusal.value), name)


@pytest.mark.parametrize(
    "alias", ["profile", "likelihood", "Likelihood-Ratio"]
)
def test_the_aliases_of_lr_are_refused_the_same_way(model, alias):
    with pytest.raises(ValueError) as refusal:
        model.cb(2.0, ROW, method=alias)
    _check_refusal(str(refusal.value), "cb", alias)


def test_a_weibull_baseline_given_to_AH_is_refused_too():
    case_data = fresh_conformance_fit("WeibullAH").data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.AH(sp.Weibull).fit(
            case_data.x, case_data.Z, c=case_data.c, n=case_data.n
        )
    with pytest.raises(ValueError, match="second optimum"):
        model.param_cb("coef_0", method="lr")


def test_the_alternatives_named_run_on_the_same_fit(model):
    est = float(np.ravel(model.hf(2.0, ROW))[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for kwargs in (
            {},
            {"method": "wald"},
            {"method": "bootstrap", "n_boot": 20, "random_state": 1},
            {"method": "bca", "n_boot": 20, "random_state": 1},
        ):
            lo, hi = np.asarray(model.cb(2.0, ROW, on="hf", **kwargs)).ravel()
            assert np.isfinite([lo, hi]).all() and lo <= est <= hi, kwargs


def test_other_additive_hazards_baselines_keep_their_bounds():
    # The refusal is WeibullAH's alone: an Exponential baseline has no
    # shape, and its likelihood-ratio bound is offered as before.
    model = fresh_conformance_fit("ExponentialAH")
    name = model.parameter_names[0]
    lo, hi = model.param_cb(name, method="lr")
    assert lo < model.params[0] < hi
