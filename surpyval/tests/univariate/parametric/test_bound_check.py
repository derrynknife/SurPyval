"""``bound_check``: one bound on a parameter confirmed by the ordinary
fit with the parameter held there (#2004), on the plain parametric models
and the parametric regressions.

The references are written out here: an Exponential's drop in closed form,
and a Weibull's, an offset Weibull's and a ``WeibullPH``'s from a profile
of a likelihood this module writes, minimised by scipy. The planted
bounds were chosen before the first run.
"""

import re
import subprocess
import sys
import warnings

import numpy as np
import pytest
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import exp1
from scipy.stats import chi2, norm

import surpyval as surv
from surpyval._likelihood_ratio import check as after_search
from surpyval.tests._helpers import fresh_conformance_fit
from surpyval.tests.conformance.registry import CASE_BY_NAME
from surpyval.univariate.parametric import (
    BoundCheck,
    _bound_check,
    _function_check,
)
from surpyval.univariate.parametric._likelihood_ratio import (
    ParametricSearches,
)

X = np.array([2.9, 4.4, 5.8, 6.7, 8.1, 9.0, 10.4, 11.9, 13.6, 17.2])
C = np.array([0, 0, 1, 0, 0, 0, 1, 0, 0, 1])
N = np.array([1, 2, 1, 3, 1, 1, 2, 1, 1, 2])
Z = np.array([1.0, 1, 0, 1, 0, 1, 0, 0, 1, 0])
#: An offset fit with a maximum: shape above 1 at the estimate.
X_OFFSET = 20 + surv.Weibull.qf((np.arange(40) + 0.5) / 40, 10, 2.5)


@pytest.fixture(scope="module")
def weibull():
    return surv.Weibull.fit(X, c=C, n=N)


@pytest.fixture(scope="module")
def ph():
    return surv.WeibullPH.fit(X, Z, c=C, n=N)


def _plant(monkeypatch, model, change):
    """``model`` with ``param_cb``'s bound changed by ``change``."""
    own = model.param_cb
    monkeypatch.setattr(
        model,
        "param_cb",
        lambda *a, **k: change(np.array(own(*a, **k))),
        raising=False,
    )


# -- against references written here ------------------------------------------


@pytest.mark.parametrize("alpha_ci", [0.2, 0.05, 0.01])
def test_exponential_drop_is_its_closed_form(alpha_ci):
    model = surv.Exponential.fit(X, c=C, n=N)
    held = [0.03, 0.06, 0.2]
    check = model.bound_check("failure_rate", alpha_ci=alpha_ci, values=held)
    r, total = N[C == 0].sum(), (N * X).sum()
    rate = r / total
    drop = 2 * ((check.held - rate) * total - r * np.log(check.held / rate))
    np.testing.assert_allclose(check.drop, drop, rtol=1e-8)
    np.testing.assert_allclose(check.p_value, chi2.sf(drop, 1), rtol=1e-7)
    assert check.expected == pytest.approx(chi2.isf(alpha_ci, 1), rel=1e-12)
    assert check.status[:2] == ["agrees", "agrees"] and check.agrees is True


def _weibull_nll(alpha, beta, x, c, n):
    H = (x / alpha) ** beta
    log_h = np.log(beta / alpha) + (beta - 1) * np.log(x / alpha)
    return float(np.sum(n * (H - (c == 0) * log_h)))


def _weibull_profile(beta, x=X, c=C, n=N):
    """The Weibull's likelihood with its scale at the best for ``beta``:
    ``alpha^beta = sum n x^beta / r``."""
    r = n[c == 0].sum()
    alpha = (np.sum(n * x**beta) / r) ** (1 / beta)
    return _weibull_nll(alpha, beta, x, c, n)


def test_weibull_drop_is_the_profile_written_out(weibull):
    best = minimize_scalar(
        _weibull_profile, bounds=(0.5, 8), options={"xatol": 1e-10}
    )
    check = weibull.bound_check("beta", values=[0.8, 1.5, 5.0])
    drop = [2 * (_weibull_profile(b) - best.fun) for b in check.held]
    np.testing.assert_allclose(check.drop, drop, rtol=1e-6)
    assert check.status == ["agrees"] * 2 + ["outside", "inside", "outside"]
    # and the bound itself is where the written profile crosses
    lower = brentq(
        lambda b: 2 * (_weibull_profile(b) - best.fun) - chi2.isf(0.05, 1),
        0.3,
        best.x,
    )
    assert check.held[0] == pytest.approx(lower, rel=1e-6)


def test_offset_weibull_drop_is_the_profile_written_out():
    model = surv.Weibull.fit(X_OFFSET, offset=True)
    one = np.ones(X_OFFSET.size)

    def profile(gamma):
        return minimize_scalar(
            lambda b: _weibull_profile(b, X_OFFSET - gamma, 0 * one, one),
            bounds=(1.0, 60.0),
            method="bounded",
            options={"xatol": 1e-9},
        ).fun

    best = minimize_scalar(
        profile,
        bounds=(10, X_OFFSET.min() - 0.01),
        method="bounded",
        options={"xatol": 1e-9},
    )
    check = model.bound_check("gamma", bound="lower", values=[15.0, 19.0])
    drop = [2 * (profile(g) - best.fun) for g in check.held]
    np.testing.assert_allclose(check.drop, drop, rtol=1e-5)
    assert check.status[0] == "agrees"


def test_weibull_ph_drop_is_the_profile_written_out(ph):
    def nll(theta, coef):
        alpha, beta = np.exp(theta)
        H = (X / alpha) ** beta * np.exp(coef * Z)
        log_h = np.log(beta / alpha) + (beta - 1) * np.log(X / alpha)
        return float(np.sum(N * (H - (C == 0) * (log_h + coef * Z))))

    options = {"xatol": 1e-10, "fatol": 1e-13, "maxiter": 4000}

    def profile(coef):
        return minimize(
            nll, [2.3, 0.6], (coef,), method="Nelder-Mead", options=options
        ).fun

    best = minimize_scalar(profile, bounds=(-3, 4), method="bounded").fun
    check = ph.bound_check("coef_0", values=[0.0, 3.0])
    drop = [2 * (profile(v) - best) for v in check.held]
    np.testing.assert_allclose(check.drop, drop, rtol=1e-6)
    assert check.status[:2] == ["agrees", "agrees"]


# -- planted bounds -----------------------------------------------------------


@pytest.mark.parametrize("which", ["weibull", "ph"])
@pytest.mark.parametrize("alpha_ci", [0.2, 0.05, 0.01])
def test_a_bound_one_percent_off_never_agrees(
    which, alpha_ci, request, monkeypatch
):
    model = request.getfixturevalue(which)
    for name in model.parameter_names:
        for factor, said in ((0.99, "short"), (1.01, "past")):
            with monkeypatch.context() as patch:
                est = float(
                    model.params[list(model.parameter_names).index(name)]
                )
                _plant(patch, model, lambda b: est + factor * (b - est))
                check = model.bound_check(name, alpha_ci=alpha_ci)
            assert check.status == [said, said], (name, factor, check)
            assert check.agrees is False
            assert check.verdicts[0].startswith(said)


@pytest.mark.parametrize("factor", [0.99, 1.01])
def test_a_bound_one_percent_of_its_value_off_never_agrees(
    weibull, factor, monkeypatch
):
    _plant(monkeypatch, weibull, lambda b: b * factor)
    check = weibull.bound_check("alpha")
    expected = ["past", "short"] if factor < 1 else ["short", "past"]
    assert check.status == expected


def test_an_open_side_is_said_and_not_judged(weibull, monkeypatch):
    _plant(monkeypatch, weibull, lambda b: np.array([0.0, b[1]]))
    check = weibull.bound_check("beta")
    assert check.status == ["open", "agrees"] and check.agrees is None
    assert np.isnan(check.drop[0]) and check.maximum[0] is None
    assert "Open:" in repr(check)
    _plant(monkeypatch, weibull, lambda b: np.array([0.0, np.inf]))
    check = weibull.bound_check("beta")
    assert check.status == ["open", "open"] and check.agrees is None


def test_a_wrong_open_end_is_never_confirmed(monkeypatch):
    # the bound is [1.34, 3.60]: a lower end planted at 0 is wrong, and the
    # check, which does not judge an open side, must not confirm the whole
    model = surv.Weibull.fit(X)
    _plant(monkeypatch, model, lambda b: np.array([0.0, b[-1]]))
    check = model.bound_check("beta")
    assert check.status == ["open", "agrees"] and check.agrees is None
    # nor with the other side wrong too, which is a failure
    _plant(monkeypatch, model, lambda b: np.array([0.0, 0.9 * b[-1]]))
    assert model.bound_check("beta").agrees is False


@pytest.mark.parametrize("bound", ["lower", "upper"])
@pytest.mark.parametrize(
    "off, status",
    [(-3e-4, "short"), (-3e-5, "agrees"), (3e-5, "agrees"), (3e-4, "past")],
)
def test_the_tolerance_is_the_one_promised(bound, off, status, monkeypatch):
    # an Exponential held where its closed-form drop is ``off`` from the
    # one expected, as a share of it: 1e-4 is what the docstring promises
    model = surv.Exponential.fit(X)
    r, total = X.size, X.sum()
    rate = r / total
    target = chi2.isf(0.1, 1) * (1 + off)

    def gap(v):
        return 2 * ((v - rate) * total - r * np.log(v / rate)) - target

    ends = (rate / 50, rate) if bound == "lower" else (rate, 50 * rate)
    at = brentq(gap, *ends, xtol=1e-15, rtol=1e-14)
    _plant(monkeypatch, model, lambda b: np.array([at]))
    check = model.bound_check("failure_rate", bound=bound)
    assert check.drop[0] == pytest.approx(target, rel=1e-8)
    assert check.status == [status]
    assert check.agrees is (status == "agrees")


def test_a_missing_bound_and_one_on_the_wrong_side(weibull, monkeypatch):
    _plant(monkeypatch, weibull, lambda b: np.array([np.nan, b[0]]))
    check = weibull.bound_check("beta")
    assert check.status == ["missing", "wrong side"]
    assert check.agrees is False


def test_a_side_the_data_end_is_open():
    # a Uniform's end cannot be inside the data: its bound towards them is
    # the extreme observation, where the drop is 0
    model = surv.Uniform.fit(X)
    check = model.bound_check("b")
    assert check.held[0] == X.max() and check.drop[0] == 0
    assert check.status == ["open", "agrees"]


def test_a_region_past_the_bound_is_said(weibull, monkeypatch):
    est = weibull.params[1]
    _plant(monkeypatch, weibull, lambda b: est + 0.5 * (b - est))
    check = weibull.bound_check("beta", values=est + 0.8 * (3.0 - est))
    assert check.status[2] in ("inside", "inside, past the bound")
    _plant(monkeypatch, weibull, lambda b: np.array([b[0], est * 1.001]))
    check = weibull.bound_check("beta", values=est * 1.01)
    assert check.status[2] == "inside, past the bound"
    assert "does not rule out another piece" not in repr(check)
    assert check.agrees is False


# -- what the refit reached ---------------------------------------------------


def test_a_refit_better_than_the_model_is_said(weibull, monkeypatch):
    monkeypatch.setattr(weibull, "_neg_ll", weibull.neg_ll() + 5.0)
    check = weibull.bound_check("beta", method="wald")
    assert check.status == ["better fit", "better fit"]
    assert "not at its maximum" in check.verdicts[0]
    assert check.agrees is None


def _reached(monkeypatch, state):
    """Every held refit said to have reached ``state``."""
    own = _bound_check._hold

    def hold(problem, value):
        out = own(problem, value)
        out.maximum = state
        return out

    monkeypatch.setattr(_bound_check, "_hold", hold)


def test_an_unverified_refit_does_not_confirm(weibull, monkeypatch):
    _reached(monkeypatch, "unverified")
    check = weibull.bound_check("beta")
    assert check.status == ["not confirmed"] * 2 and check.agrees is False
    # but a drop too small is shown all the same: the true one is smaller
    est = weibull.params[1]
    _plant(monkeypatch, weibull, lambda b: est + 0.9 * (b - est))
    assert weibull.bound_check("beta").status == ["short", "short"]


def test_a_model_not_at_a_maximum_confirms_nothing(weibull, monkeypatch):
    monkeypatch.setattr(weibull, "maximum", "unverified")
    check = weibull.bound_check("beta")
    assert check.status == ["model not at a maximum"] * 2
    assert check.agrees is False


def test_a_refit_that_raises_is_said(weibull, monkeypatch):
    def fail(self, x, fixed=None, **kwargs):
        raise ValueError("no fit today")

    monkeypatch.setattr(type(weibull.dist), "fit", fail)
    check = weibull.bound_check("beta")
    assert check.status == ["refit failed"] * 2 and check.agrees is False
    assert check.messages[0] == "no fit today"
    assert "no fit today" in repr(check)


# -- the models it takes ------------------------------------------------------

LFP = {"x": [*X, 40.0], "c": [0] * 10 + [1], "n": [1] * 10 + [8]}
FITS = {
    "censored and counted": (surv.Weibull, {"x": X, "c": C, "n": N}, {}),
    "left and interval": (
        surv.Weibull,
        {"xl": [-np.inf, 3, 5, 6, 8, 9], "xr": [2, 4, 5, 9, 8, np.inf]},
        {},
    ),
    "truncated": (surv.Weibull, {"x": X_OFFSET, "tl": 20.0}, {}),
    "offset": (surv.Weibull, {"x": X_OFFSET}, {"offset": True}),
    "limited failure": (surv.Weibull, LFP, {"lfp": True}),
    "zero inflated": (surv.Weibull, {"x": [0, 0, 0, *X]}, {"zi": True}),
    "one held": (surv.Weibull, LFP, {"lfp": True, "fixed": {"beta": 2.0}}),
    "hazard ratio": (surv.Weibull, {"x": X}, {"hr": 2.0}),
    "discrete": (surv.Geometric, {"x": [1, 2, 2, 3, 5, 8]}, {}),
}


@pytest.mark.parametrize("name", FITS)
@pytest.mark.parametrize("alpha_ci", [0.2, 0.01])
def test_every_kind_of_fit_agrees(name, alpha_ci):
    dist, data, options = FITS[name]
    model = dist.fit(**data, **options)
    held = options.get("fixed", {})
    checked = [p for p in model.param_map if p not in held]
    assert checked
    for x in checked:
        check = model.bound_check(x, alpha_ci=alpha_ci)
        assert set(check.status) <= {"agrees", "open"}, check
        # (the estimate held gives back the model's own fit)
        same = model.bound_check(x, method="lr", values=check.estimate)
        assert abs(same.drop[-1]) < 1e-6 and same.status[-1] == "inside"


def test_a_refit_that_runs_off_is_followed_from_the_estimate():
    # held at the upper bound at 0.2, both starts run the offset onto the
    # first failure, where the likelihood is unbounded; followed from the
    # estimate, the refit keeps the maximum short of it (a drop of 1.6424
    # at gamma = -1.978, by a profile written out)
    case = CASE_BY_NAME["Weibull[offset]"]
    check = case.fit(case.data()).bound_check("alpha", alpha_ci=0.2)
    assert check.status == ["agrees", "agrees"], check


#: 35 lives, right-truncated.
X_TRUNCATED = [
    1.7353, 3.5704, 7.9106, 9.9952, 6.3646, 9.3227, 0.5326, 3.5294, 7.2184,
    4.77, 7.8282, 4.1592, 12.1855, 9.8563, 4.9428, 4.5471, 2.8546, 9.6326,
    3.8831, 5.0331, 9.9501, 7.0106, 7.918, 3.2625, 3.6057, 0.817, 1.1707,
    8.2077, 11.3385, 3.6895, 5.0726, 10.1275, 10.4787, 2.2418, 8.5404,
]  # fmt: skip


def test_a_refit_whose_best_is_at_a_limit_goes_on_to_it(monkeypatch):
    # With mu held at the upper bound the best GeneralizedGamma is its limit
    # as lambda grows, F(x) = (x / exp(mu)) ** power, which the truncation
    # does not touch. An ordinary fit stops on the way there, at a drop of
    # 1.78 for 1.64 (#2043)
    with pytest.warns(UserWarning, match="A local maximum"):
        model = surv.GeneralizedGamma.fit(X_TRUNCATED, tr=13.513035437082303)
    n, logs = len(X_TRUNCATED), np.sum(np.log(X_TRUNCATED))

    def drop(mu):
        power = n / (n * mu - logs)
        best = n * np.log(power) + (power - 1) * logs - n * power * mu
        return 2 * (-best - model.neg_ll())

    end = brentq(lambda mu: drop(mu) - chi2.ppf(0.8, 1), 2.51, 2.6)
    assert end == pytest.approx(2.52337769, abs=1e-8)  # what param_cb gives
    past = end + 0.01 * (end - model.params[0])
    # The same law up to the last failure is above the fit itself, by 0.065:
    # its bounds are not confirmed for that. What the refits reach is asked
    # of it as a fit that is the maximum
    assert drop(np.log(max(X_TRUNCATED))) == pytest.approx(-0.1297, abs=1e-4)
    assert model.bound_check("mu", alpha_ci=0.1, bound="upper").status == [
        "model not at a maximum"
    ]
    monkeypatch.setattr(model, "maximum", "not proven")
    for held, status in ((end, "agrees"), (past, "past")):
        monkeypatch.setattr(
            model,
            "param_cb",
            lambda *a, held=held, **k: np.array([held]),
            raising=False,
        )
        check = model.bound_check("mu", alpha_ci=0.1, bound="upper")
        assert check.status == [status], check
        assert check.drop[0] == pytest.approx(drop(held), abs=1e-5)


#: 23 lives, left-truncated.
X_LEFT = [
    10.4084, 17.9698, 10.783, 7.4651, 7.5637, 7.2902, 9.2294, 14.4478,
    8.1874, 8.063, 17.7493, 7.0517, 9.7958, 15.7888, 9.6054, 15.6848,
    17.8224, 8.9944, 14.6744, 7.2119, 11.9773, 9.627, 7.5049,
]  # fmt: skip


def test_a_refit_whose_best_is_at_a_shape_of_0_is_judged():
    # With beta held at its lower bound the truncated Gamma fits best as
    # its shape falls to 0, where its density is exp(-beta x) / x over
    # E1(beta tl): the drop was the one expected, and "not confirmed"
    tl = 6.881019809284883
    model = surv.Gamma.fit(X_LEFT, tl=tl)
    x = np.array(X_LEFT)

    def drop(beta):
        best = np.sum(-beta * x - np.log(x)) - x.size * np.log(exp1(beta * tl))
        return 2 * (-best - model.neg_ll())

    check = model.bound_check("beta", alpha_ci=0.2, bound="two-sided")
    assert check.status == ["agrees", "agrees"], check
    assert check.drop[0] == pytest.approx(drop(check.held[0]), abs=1e-5)


@pytest.mark.parametrize("bound", ["lower", "upper"])
@pytest.mark.parametrize("alpha_ci", [0.05, 0.5, 0.7])
def test_one_sided_bounds(weibull, bound, alpha_ci):
    est = float(weibull.params[1])
    check = weibull.bound_check(
        "beta", bound=bound, alpha_ci=alpha_ci, values=[0.97 * est, 2 * est]
    )
    assert check.sides == [bound, "value", "value"]
    assert check.expected == pytest.approx(
        chi2.isf(2 * min(alpha_ci, 1 - alpha_ci), 1), abs=1e-12
    )
    assert check.status[0] == "agrees", check
    if alpha_ci == 0.5:
        assert check.expected == 0 and check.held[0] == pytest.approx(est)
    if alpha_ci == 0.05:
        assert check.p_value[0] == pytest.approx(0.1, rel=1e-4)
        assert check.status[1:] == (
            ["inside", "not bounded"]
            if bound == "lower"
            else ["not bounded", "outside"]
        )
    if alpha_ci == 0.7:
        assert check.status[1:] == ["not judged"] * 2


def test_a_saved_model_with_its_data_is_checked(weibull):
    back = surv.from_dict(weibull.to_dict(with_data=True))
    a, b = weibull.bound_check("beta"), back.bound_check("beta")
    np.testing.assert_allclose(a.drop, b.drop, rtol=1e-8)
    assert b.agrees is True


def test_regressions_agree(ph):
    import pandas as pd

    df = pd.DataFrame({"t": X, "c": C, "load": Z, "g": list("ababbaabba")})
    named = surv.WeibullPH.fit_from_df(
        df, x_col="t", c_col="c", formula="load + g"
    )
    held = surv.WeibullPH.fit_from_df(
        df, x_col="t", c_col="c", Z_cols=["load"], fixed={"load": 0.5}
    )
    centred = surv.WeibullAFT.fit(X, Z + 50, c=C, center=True)
    only = surv.ExponentialPH.fit(X, Z, c=C, fixed={"failure_rate": 0.08})
    centred_only = surv.ExponentialPH.fit(
        X, Z, c=C, center=True, fixed={"failure_rate": 0.08}
    )
    i = np.repeat(np.arange(10), 2)
    xl = np.column_stack([0 * X, X / 2]).ravel()
    xr = np.column_stack([X / 2, X]).ravel()
    c = np.column_stack([0 * C + 1, C]).ravel()
    Zt = np.column_stack([Z, 1 - Z]).ravel()
    tvc = [
        f.fit_tvc(i, xl, xr, c, Zt) for f in (surv.WeibullPH, surv.WeibullAFT)
    ]
    for model, name in (
        (ph, "beta"),
        (named, "load"),
        (named, "g[T.b]"),
        (held, "beta"),
        (centred, "alpha"),
        (centred, "coef_0"),
        (only, "coef_0"),
        (centred_only, "coef_0"),
        (tvc[0], "coef_0"),
        (tvc[1], "alpha"),
        (tvc[1], "coef_0"),
    ):
        check = model.bound_check(name)
        assert check.status == ["agrees", "agrees"], check


# -- other methods ------------------------------------------------------------


def test_another_method_has_a_p_value_and_no_verdict(weibull):
    check = weibull.bound_check("beta", method="wald", values=1.0)
    assert check.status == ["", "", ""] and check.agrees is None
    assert np.isnan(check.expected) and check.verdicts == ["", "", ""]
    np.testing.assert_allclose(check.p_value, chi2.sf(check.drop, 1))
    np.testing.assert_array_equal(check.held[:2], weibull.param_cb("beta"))
    assert "none for this method" in repr(check)
    for method in (None, "LR", "profile"):
        got = weibull.bound_check("beta", method=method)
        assert np.isfinite(got.expected) == (method is not None)


@pytest.mark.parametrize("method", ["bootstrap", "bca"])
def test_a_methods_options_are_passed_on(weibull, method):
    options = {"n_boot": 25, "random_state": 3}
    check = weibull.bound_check("beta", method=method, bound_options=options)
    np.testing.assert_array_equal(
        check.held, weibull.param_cb("beta", method=method, **options)
    )


def test_an_exact_bound():
    model = surv.Exponential.fit(X)
    check = model.bound_check("failure_rate", method="exact")
    np.testing.assert_array_equal(
        check.held, model.param_cb("failure_rate", method="exact")
    )
    assert check.status == ["", ""] and np.isfinite(check.drop).all()


# -- refusals -----------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs, words",
    [
        ({"on": "rmst"}, "one of sf, ff, Hf, hf, df, param, quantile, mean"),
        ({"x": "gamma"}, r"unknown parameter 'gamma'.*\['alpha', 'beta'\]"),
        ({"x": 3}, "name the parameter"),
        ({"bound": "both"}, "bound"),
        ({"alpha_ci": 2}, "alpha_ci"),
        ({"method": 3}, "method must be the name"),
        ({"method": "score"}, "method"),
        ({"values": [1, np.nan]}, "values: give finite numbers"),
        ({"values": "far"}, "values: give finite numbers"),
        ({"values": -1.0}, "only within its range, 0 to inf"),
        ({"bound_options": 3}, "must be a dict"),
        ({"bound_options": {"alpha_ci": 0.1}}, "own argument"),
        ({"bound_options": {"boots": 9}}, "not a keyword of param_cb.*n_boot"),
    ],
)
def test_an_argument_it_does_not_take_is_refused(weibull, kwargs, words):
    with pytest.raises(ValueError, match=words):
        weibull.bound_check(**{"x": "beta", **kwargs})


def _weighted():
    return surv.Weibull.fit(X, w=N)


@pytest.mark.parametrize(
    "make, x, words",
    [
        (
            lambda: surv.from_dict(surv.Weibull.fit(X).to_dict()),
            "beta",
            "restored with from_dict.*with_data=True",
        ),
        (
            lambda: surv.Weibull.from_params([10, 2]),
            "beta",
            "built from parameters",
        ),
        (lambda: surv.Weibull.fit(X, how="MPP"), "beta", "fitted by 'MPP'"),
        (_weighted, "beta", "weights w.*wald"),
        (lambda: surv.Bernoulli.fit([0, 1, 1]), "p", "takes no fixed="),
        (
            lambda: surv.Weibull.fit(X, fixed={"beta": 2.0}),
            "beta",
            "is fixed.*refit with 'beta' free",
        ),
        (
            lambda: surv.from_dict(surv.WeibullPH.fit(X, Z).to_dict()),
            "beta",
            "restored with from_dict",
        ),
        (
            lambda: surv.WeibullPH.fit(X, Z, fixed={"coef_0": 0.2}),
            "coef_0",
            "is fixed",
        ),
        (lambda: surv.WeibullPH.fit(X, Z), "gamma", "unknown parameter"),
        # (what the bound itself refuses, in its own words)
        (lambda: surv.GammaAH.fit(X, Z), "beta", "no likelihood-ratio"),
    ],
)
def test_a_model_it_cannot_check_is_refused(make, x, words):
    with pytest.raises(ValueError, match=words):
        make().bound_check(x)


def test_an_aliased_coefficient_is_refused():
    with pytest.warns(UserWarning):
        model = surv.WeibullPH.fit(X, np.column_stack([Z, 2 * Z]))
    name = model.parameter_names[2 + int(model.aliased[0])]
    with pytest.raises(ValueError, match="aliased.*cannot determine"):
        model.bound_check(name)


def test_an_accelerated_life_model_and_a_penalised_fit_are_refused():
    stress = np.array([300.0] * 5 + [350.0] * 5)
    model = surv.AcceleratedLife(
        surv.Weibull, surv.univariate.regression.Power
    ).fit(X, stress)
    with pytest.raises(ValueError, match="not a parameter of this accel"):
        model.bound_check("alpha")
    penalised = surv.WeibullPH.fit(X, Z, penalizer=0.1)
    with pytest.raises(ValueError, match="penalised fit"):
        penalised.bound_check("beta")


def test_a_row_of_covariates_is_refused():
    model = surv.WeibullDistributional.fit(np.tile(X, 2), np.tile(Z, 2))
    with pytest.raises(ValueError, match="Z asks param_cb"):
        model.bound_check("beta", bound_options={"Z": [[0.0]]})


# -- the result ---------------------------------------------------------------


def test_print_and_plot(weibull, monkeypatch):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    check = weibull.bound_check("beta", values=[1.5, 5.0])
    assert isinstance(check, BoundCheck)
    text = str(check)
    assert "Expected drop    : 3.84146" in text
    assert "Agrees: the drop is the one expected" in text
    assert "does not rule out another piece of the region" in text
    assert "not that such intervals hold the true value" in text
    # no fit is run to draw it
    monkeypatch.setattr(_bound_check, "_hold", None)
    ax = check.plot()
    drawn = {line.get_label(): line for line in ax.lines}
    np.testing.assert_array_equal(drawn["Bound"].get_xdata(), check.held[:2])
    np.testing.assert_array_equal(
        drawn["Values held"].get_ydata(), check.drop[2:]
    )
    assert drawn["Expected drop, 3.841"].get_ydata()[0] == check.expected
    _, own = plt.subplots()
    assert check.plot(ax=own) is own
    plt.close("all")


def test_it_does_not_load_the_likelihood_ratio_engine():
    # the held refits are independent of the searches they check: a Wald
    # check, refits and all, never loads the likelihood-ratio search
    code = (
        "import sys, surpyval as s\n"
        "from surpyval.univariate.parametric import _bound_check as b\n"
        "names = {k for k, v in vars(b).items()\n"
        "         if '_likelihood_ratio' in getattr(v, '__module__', '')}\n"
        "assert not names, names\n"
        "m = s.Weibull.fit([3, 4, 6, 7, 9])\n"
        "p = b._plain_problem(m, 'beta')\n"
        "calls = []\n"
        "def trace(frame, event, arg):\n"
        "    if '_likelihood_ratio' in frame.f_code.co_filename:\n"
        "        calls.append(frame.f_code.co_name)\n"
        "sys.setprofile(trace)\n"
        "held = b._hold(p, 1.5)\n"
        "sys.setprofile(None)\n"
        "assert not calls, calls\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# -- the warnings that send a user here ---------------------------------------


@pytest.mark.usefixtures("searched_for")
@pytest.mark.parametrize("bound", ["two-sided", "lower", "upper"])
@pytest.mark.parametrize(
    "fixture, name, compare",
    [
        ("Weibull", "beta", "method='bootstrap'"),
        ("WeibullPH", "coef_0", "another of the methods param_cb offers"),
    ],
)
def test_a_bound_not_confirmed_says_to_check_it_here(
    fixture, name, compare, bound, monkeypatch
):
    # The check after the search made to fail: the warning gives the call
    # to make, which runs on the fit in hand and finds this bound right.
    model = fresh_conformance_fit(fixture)
    with monkeypatch.context() as mp:
        mp.setattr(after_search, "_beyond", lambda *a: np.zeros(2))
        with pytest.warns(RuntimeWarning, match="not confirmed") as said:
            model.param_cb(name, alpha_ci=0.1, bound=bound, method="lr")
    text = str(said[0].message)
    call = re.search(r"Check it with (bound_check\(.*?\)), which", text)
    assert call and compare in text, text
    check = eval(f"model.{call.group(1)}", {"model": model})
    assert set(check.status) == {"agrees"}
    assert len(check.status) == (2 if bound == "two-sided" else 1)
    assert check.expected == pytest.approx(
        chi2.isf(0.1 if bound == "two-sided" else 0.2, 1)
    )


@pytest.mark.usefixtures("searched_for")
def test_a_bound_being_checked_is_not_said_to_need_it(weibull, monkeypatch):
    monkeypatch.setattr(after_search, "_beyond", lambda *a: np.zeros(2))
    model = surv.Weibull.fit(X, c=C, n=N)
    with pytest.warns(RuntimeWarning, match="not confirmed") as said:
        model.bound_check("beta")
    text = " ".join(str(w.message) for w in said)
    assert "The status this check gives the bound says whether it is" in text
    assert "Check it with" not in text


def test_a_fit_it_does_not_take_is_not_sent_here(monkeypatch):
    # A weighted fit: bound_check refuses it, so the warning names the
    # methods alone. A model that has no bound_check is told neither.
    model = surv.Weibull.fit(X, c=C, w=np.linspace(0.5, 1.5, X.size))
    assert _bound_check.advice(model, "beta", 0.05, "two-sided") is None
    held = surv.Weibull.fit(X, c=C, fixed={"beta": 2.0})
    assert _bound_check.advice(held, "beta", 0.05, "two-sided") is None
    assert _bound_check.advice(held, "alpha", 0.05, "two-sided")
    model = fresh_conformance_fit("WienerProcess")
    assert _bound_check.advice(model, "mu", 0.05, "two-sided") is None


@pytest.fixture(scope="module")
def beta4():
    # 40 values known to 0.1
    x = np.sort(np.random.default_rng(1).beta(4, 4, 40))
    low = np.floor(x / 0.1) * 0.1
    return surv.Beta4.fit(
        x=np.column_stack([low, low + 0.1]), c=np.full(40, 2)
    )


def test_a_beta4s_interval_censored_bound_is_the_regions(beta4):
    # It was 1.4303, short of the region, as the start of the first interval
    # was taken for a limit on "a" (#1872). The drop is the one expected; the
    # check does not confirm it, as it can miss a part of a Beta4's region.
    with pytest.warns(RuntimeWarning, match="can be short of the region's"):
        check = beta4.bound_check("alpha", alpha_ci=0.2, bound="lower")
    assert check.held[0] == pytest.approx(1.365734, rel=1e-5)
    assert check.drop[0] == pytest.approx(check.expected, rel=1e-4)
    assert check.status == ["not confirmed"], check


def test_a_beta4s_short_bound_is_shown_here(beta4, monkeypatch):
    monkeypatch.setattr(
        ParametricSearches, "_param_cb_lr", lambda *a: np.array([1.43028])
    )
    with pytest.warns(RuntimeWarning, match="can be short of the region's"):
        check = beta4.bound_check("alpha", alpha_ci=0.2, bound="lower")
    assert check.status == ["short"], check


def test_every_finite_beta4_bound_says_it_can_be_short(beta4, monkeypatch):
    # (the searches are planted: what is tested is what is said of them)
    out = np.array([[1.2, 3.4]])
    for name in ("_param_cb_lr", "_cb_lr", "_summary_cb_lr"):
        monkeypatch.setattr(ParametricSearches, name, lambda *a, **k: out)
    says = "can be short of the region's extreme"
    with pytest.warns(RuntimeWarning, match=says) as said:
        beta4.param_cb("alpha", method="lr")
    assert "bound_check(" not in str(said[0].message)
    assert "method='bootstrap'" in str(said[0].message)
    for call in (
        lambda: beta4.cb([0.5], method="lr"),
        lambda: beta4.quantile_cb(0.5, method="lr"),
        lambda: beta4.mean_cb(method="lr"),
    ):
        with pytest.warns(RuntimeWarning, match=says) as said:
            call()
        assert len(said) == 1
        assert "bound_check(" not in str(said[0].message)
        assert "method='bootstrap'" in str(said[0].message)


def test_an_open_beta4_bound_is_not_said_to_be_short(beta4, monkeypatch):
    out = np.array([0.0, np.inf])
    monkeypatch.setattr(ParametricSearches, "_param_cb_lr", lambda *a: out)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        beta4.param_cb("alpha", method="lr")


def test_a_beta4_with_its_ends_held_is_a_beta_and_says_nothing():
    x = np.array([0.12, 0.2, 0.31, 0.38, 0.44, 0.5, 0.57, 0.63, 0.72, 0.85])
    both = surv.Beta4.fit(x, fixed={"a": 0.0, "b": 1.0})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = both.param_cb("alpha", method="lr")
        both.quantile_cb(0.1, method="lr")
    want = surv.Beta.fit(x).param_cb("alpha", method="lr")
    np.testing.assert_allclose(found, want, rtol=1e-6)


def test_a_beta4_one_sided_bound_at_one_half_says_nothing(beta4):
    # (it is the estimate)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = beta4.param_cb("alpha", 0.5, bound="lower", method="lr")
    np.testing.assert_allclose(found, beta4.params[0], rtol=1e-6)


@pytest.mark.parametrize("columns", [[0, 0], [0, 1, 2]])
def test_an_aliased_column_does_not_take_the_place_of_the_one_held(columns):
    # A column given twice, and one that is the sum of two others: the
    # bound is that of the fit without it, and so is the check of it.
    other = np.array([0.3, -1.2, 0.8, 1.5, -0.4, 0.1, -0.9, 0.6, 1.1, -0.7])
    every = np.column_stack([Z, other, Z + other])
    model = surv.WeibullPH.fit(X, every[:, columns], c=C, n=N)
    without = surv.WeibullPH.fit(X, every[:, columns[:-1]], c=C, n=N)
    assert model.aliased.tolist() == [len(columns) - 1]
    for name in without.parameter_names:
        check = model.bound_check(name)
        assert check.status == ["agrees", "agrees"], (name, check)
        want = without.bound_check(name)
        np.testing.assert_allclose(check.held, want.held, rtol=1e-6)
        np.testing.assert_allclose(check.drop, want.drop, rtol=1e-5)


def test_an_infinite_mean_of_a_family_known_for_it_says_it_can_be_finite(
    monkeypatch,
):
    # A family whose search can run off to an infinite mean says so with
    # ``_lr_can_run_off``, as the ExpoWeibull did (#2047). (The search and
    # the word are planted.)
    model = fresh_conformance_fit("ExpoWeibull")
    monkeypatch.setattr(
        type(model.dist), "_lr_can_run_off", "it can run off", raising=False
    )
    out = np.array([[6.43, np.finfo(float).max]])
    monkeypatch.setattr(
        ParametricSearches, "_summary_cb_lr", lambda *a, **k: out
    )
    for call in (
        lambda: model.mean_cb(alpha_ci=0.01, method="lr"),
        lambda: model.mrl_cb(5.0, alpha_ci=0.01, method="lr"),
    ):
        with pytest.warns(RuntimeWarning, match="can be infinite") as said:
            assert np.isposinf(np.ravel(call())[-1])
        assert "method='bootstrap'" in str(said[0].message)
    out[0, 1] = 14.2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.mean_cb(alpha_ci=0.05, method="lr")


# -- a refit at the lower of two maxima ------------------------------------

#: 8 lives, each with its own left truncation.
X_EIGHT = [1.74615, 1.10631, 0.62432, 3.1228, 2.94021, 4.06795, 1.29778]
X_EIGHT += [3.94442]
TL_EIGHT = [0.08479, 0.30546, 0.55904, 0.35951, 1.94731, 0.12529, 0.28622]
TL_EIGHT += [0.63189]


#: 20 lives in one window.
X_TWENTY = [3.882578, 5.550245, 8.208459, 6.049881, 6.175604, 6.566615]
X_TWENTY += [4.509521, 3.923751, 9.969051, 8.312377, 5.520997, 6.771432]
X_TWENTY += [8.967053, 6.663781, 8.239137, 6.948684, 9.238394, 7.88358]
X_TWENTY += [6.938003, 8.598168]


def _least_drop(model, sf):
    """The least drop of a BirnbaumSaunders with ``sf(2.343177)`` held, over
    a fine grid of its alpha (which then gives beta)."""
    log_alpha = np.linspace(-1.5, 9.0, 4001)
    # sqrt(x / beta) - sqrt(beta / x) = -alpha * qnorm(sf)
    half = -0.5 * np.exp(log_alpha) * norm.ppf(sf)
    beta = 2.343177 / (half + np.sqrt(half**2 + 1.0)) ** 2
    neg_ll = [
        model.dist._neg_ll_func(model.surv_data, a, b, 0.0, 0.0, 1.0)
        for a, b in zip(np.exp(log_alpha), beta)
    ]
    return 2.0 * (np.nanmin(neg_ll) - model.neg_ll())


def test_a_function_held_where_the_likelihood_has_two_maxima(monkeypatch):
    # Followed from the estimate the refit is at the nearer maximum, whose
    # drop is 4.52 at 0.113, where 3.84 is allowed; the other's is 2.81
    model = surv.BirnbaumSaunders.fit(X_EIGHT, tl=TL_EIGHT)
    # (the bound is planted, 3.8415 by the nearer maximum: it is short, and
    # was "agrees")
    monkeypatch.setattr(
        model,
        "cb",
        lambda *a, **k: np.array([0.126043738528]),
        raising=False,
    )
    check = model.bound_check(
        2.343177, on="sf", bound="lower", alpha_ci=0.025, values=0.113
    )
    assert check.status == ["short", "inside, past the bound"], check
    for held, drop in zip(check.held, check.drop):
        assert drop == pytest.approx(_least_drop(model, held), abs=1e-4)


def test_a_parameter_held_where_the_likelihood_has_two_maxima():
    # With alpha held at 4.118 the refit from the estimate is at the nearer
    # maximum over beta, whose drop is 1.99 where 1.64 is allowed: it said
    # "outside". The other's is 0.22
    model = surv.BirnbaumSaunders.fit(X_TWENTY, tl=3.651091, tr=10.18542)
    check = model.bound_check("alpha", alpha_ci=0.2, values=4.118)
    assert check.status == ["agrees", "open", "inside"], check
    least = min(
        model.dist._neg_ll_func(model.surv_data, 4.118, b, 0.0, 0.0, 1.0)
        for b in np.geomspace(1e-3, 1e6, 8001)
    )
    assert check.drop[2] == pytest.approx(
        2 * (least - model.neg_ll()), abs=1e-4
    )


def test_a_refit_that_has_not_settled_does_not_replace_one_on_the_edge():
    # Its drop was 0.00002 smaller, and the right bound "not confirmed"
    r = np.random.default_rng(3008)
    u = r.uniform(0.0, 0.6, r.integers(8, 45))
    x = surv.InverseGaussian.qf(u, 30.0, 40.0)
    model = surv.InverseGaussian.fit(
        x, tr=surv.InverseGaussian.qf(0.6, 30.0, 40.0)
    )
    check = model.bound_check(
        0.1, on="quantile", alpha_ci=0.1, bound="upper", method="lr"
    )
    assert check.status == ["agrees"]


def test_a_likelihood_without_its_digits_is_no_better_maximum():
    # In a window with 7% of the lives a LogNormal's probability of it, at a
    # sigma of 2e13, is 8e-15: a difference with no digits left. The look
    # for another maximum took the noise for one: a drop of 1.24, "short"
    # (1.667 there in exact arithmetic), of a right bound
    rng = np.random.default_rng(77001)
    u = rng.uniform(0.9, 0.97, rng.integers(6, 25))
    tl, tr = surv.LogNormal.qf([0.9, 0.97], 3.0, 0.7)
    model = surv.LogNormal.fit(surv.LogNormal.qf(u, 3.0, 0.7), tl=tl, tr=tr)
    check = model.bound_check("mu", alpha_ci=0.1, bound="upper")
    assert check.status == ["agrees"], check


def test_what_a_windows_probability_has_lost_is_worked_out():
    data = surv.SurpyvalData([2.0, 3.0], tl=[1.0, -np.inf], tr=[4.0, 9.0])
    # Exponential: exp(-r) - exp(-4 r) is about 3 r, of two numbers near 1;
    # a window with one end has no difference
    for rate in (1e-3, 1e-9):
        found = _function_check._window_error(
            surv.Exponential, data, np.array([rate]), 0.0
        )
        assert found == pytest.approx(
            4 * np.finfo(float).eps * 4 * rate / (3 * rate), rel=0.01
        )
    for sigma in (1e3, 1e9):
        found = _function_check._window_error(
            surv.Normal, data, np.array([0.0, sigma]), 0.0
        )
        lost = 0.5 / (3 / sigma * norm.pdf(0))
        assert found == pytest.approx(4 * np.finfo(float).eps * lost, rel=0.01)
