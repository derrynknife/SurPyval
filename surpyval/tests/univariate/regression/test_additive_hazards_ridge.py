"""The ridge along which a parametric additive hazards likelihood is
unbounded: the baseline concentrating at the last failure, x*
(``additive_hazards._ridge``).

Most tests use the conformance registry's additive hazards fixture: 32
units, 27 failures and 5 right-censored, two covariates that add hazard,
and the largest observation, x* = 16.977, a failure.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import linprog

import surpyval as sp
from surpyval.tests._helpers import json_round_trip
from surpyval.tests.conformance.registry_fixtures import ah_data
from surpyval.univariate.regression.additive_hazards._ridge import (
    _feasible,
    find_ridge,
)
from surpyval.utils.no_maximum import combined_maximum
from surpyval.utils.surpyval_data import SurpyvalData

X_STAR = 16.977
FITTERS = {
    "Weibull": sp.WeibullAH,
    "LogNormal": sp.LogNormalAH,
    "Normal": sp.NormalAH,
    "Gumbel": sp.GumbelAH,
    "Logistic": sp.LogisticAH,
    "Gamma": sp.GammaAH,
    "Gompertz": sp.AH(sp.Gompertz),
}
#: A spread at which each baseline is at its limit in doubles, and how
#: close its log-likelihood then is to the limit's. (A Gamma's mean,
#: alpha / beta, is x* to 1e-16 of it, and a Gompertz's cumulative hazard
#: overflows past a shape of 709 / x*.)
FAR = {name: (1e-8, 1e-6) for name in FITTERS}
FAR["Gamma"] = (1e-6, 1e-4)


def _quiet(fit, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit(*args, **kwargs)


def _fit_with(name, extra=None, **kwargs):
    """The model of baseline ``name`` on the fixture, with the row
    ``extra`` (x, Z, c) added."""
    d = ah_data()
    x, Z, c, n = d["x"], d["Z"], d["c"], d["n"]
    if extra is not None:
        x = np.append(x, extra[0])
        Z = np.vstack([Z, extra[1]])
        c = np.append(c, extra[2])
        n = np.append(n, 1)
    fitter = FITTERS.get(name) or getattr(sp, name + "AH")
    return _quiet(fitter.fit, x, Z, c=c, n=n, **kwargs)


def _ridge(model, held=()):
    return find_ridge(model.model, model.data, model.params, set(held))


# ---------------------------------------------------------------------------
# The Weibull baseline in closed form
# ---------------------------------------------------------------------------
def _weibull_nll(alpha, beta, coef):
    """The WeibullAH negative log-likelihood written out: H = (t/alpha)^beta
    + c'Z t and h = (beta/alpha)(t/alpha)^(beta-1) + c'Z, summed as
    n (H - [failure] log h) (exact and right-censored rows only)."""
    d = ah_data()
    t, Z, n = d["x"], d["Z"], d["n"]
    event = d["c"] == 0
    with np.errstate(all="ignore"):
        log_ratio = np.log(t / alpha)
        H = np.exp(beta * log_ratio) + (Z @ coef) * t
        h = (beta / alpha) * np.exp((beta - 1.0) * log_ratio) + Z @ coef
        return float(np.sum(n * (H - np.where(event, np.log(h), 0.0))))


def _weibull_refit(alpha, beta, coef):
    """The coefficients that minimise ``_weibull_nll`` with the baseline
    held, by Newton's method on the closed-form gradient and Hessian."""
    d = ah_data()
    t, Z, n = d["x"], d["Z"], d["n"]
    event = (d["c"] == 0).astype(float)
    coef = np.array(coef, dtype=float)
    with np.errstate(all="ignore"):
        h0 = (beta / alpha) * np.exp((beta - 1.0) * np.log(t / alpha))
    for _ in range(100):
        h = h0 + Z @ coef
        g = Z.T @ (n * t) - Z.T @ (n * event / h)
        H = (Z * (n * event / h**2)[:, None]).T @ Z
        step = np.linalg.solve(H, g)
        coef = coef - step
        if np.max(np.abs(step)) < 1e-15:
            break
    return coef, _weibull_nll(alpha, beta, coef)


def test_the_closed_form_is_the_models_likelihood():
    model = _fit_with("Weibull")
    alpha, beta, *coef = model.params
    ours = _weibull_nll(alpha, beta, np.array(coef))
    assert ours == pytest.approx(model.neg_ll(), rel=1e-12)


def test_the_weibull_ridge_is_the_closed_forms():
    # Twice the fall of the log-likelihood from the fit along alpha = x*
    # and beta growing, the coefficients refitted: above the fit from a
    # shape of about 2e4 on
    model = _fit_with("Weibull")
    ridge = _ridge(model)
    assert ridge.x_star == X_STAR
    coef = np.array(model.params[2:])
    for beta, deviance in (
        (1e4, 1.27),
        (1e5, -3.33),
        (1e6, -7.94),
        (1e8, -17.15),
        (1e12, -35.57),
    ):
        coef, nll = _weibull_refit(X_STAR, beta, coef)
        assert 2.0 * (nll - model.neg_ll()) == pytest.approx(
            deviance, abs=5e-3
        )
        # (the package's is the limit's, to the first order in 1 / beta)
        assert -ridge.log_likelihood(1.0 / beta) == pytest.approx(
            nll, abs=10.0 / beta + 1e-6
        )
    np.testing.assert_allclose(ridge.coef, coef, rtol=1e-4)
    assert ridge.passes_at(-model.neg_ll()) == "beta is above about 1e+04"


# ---------------------------------------------------------------------------
# Every baseline, on the package's own likelihood
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", [k for k in FITTERS if k != "Gompertz"])
def test_the_likelihood_is_higher_along_the_ridge_than_at_the_fit(name):
    model = _fit_with(name)
    ridge = _ridge(model)
    eps, close = FAR[name]
    nll = [
        float(
            model.model.neg_ll(
                model.data, *ridge.path.params(X_STAR, e), *ridge.coef
            )
        )
        for e in (eps, eps / 10.0)
    ]
    assert nll[0] < model.neg_ll() - 2.0
    # ... and rises as the log of the hazard at x*
    assert nll[0] - nll[1] == pytest.approx(np.log(10.0), abs=close)
    assert -nll[0] == pytest.approx(ridge.log_likelihood(eps), abs=close)


def _every_kind_of_row():
    """25 units with every kind of censoring and truncation the limit
    treats apart: times before, at and past x* = 1."""
    rng = np.random.default_rng(4)
    n = 25
    x = np.sort(rng.choice(np.arange(10, 60), n, replace=False)) / 60.0
    x[-1] = 1.0
    Z = rng.uniform(-0.5, 1.5, (n, 2))
    Z[:, 0] = np.abs(Z[:, 0]) + 0.05
    c = np.zeros(n, dtype=int)
    xs = np.column_stack([x, x])
    c[[1, 5]] = 1
    c[[3, 8]] = -1
    c[[4, 9, 12]] = 2
    xs[4, 1] += 0.05  # an interval before x*, one ending at it, one past
    xs[9, 1], xs[12, 1] = 1.0, 3.0
    for row, code, time in ((14, -1, 1.0), (15, 1, 1.0), (17, -1, 2.0)):
        c[row], xs[row] = code, time
    xs[16] = 1.0  # a second failure at x*
    tl, tr = np.zeros(n), np.full(n, np.inf)
    tl[[6, 7, 18]] = 0.1
    tr[[7, 10]], tr[19] = 0.97, 1.5
    data = SurpyvalData(xs, c, np.ones(n), np.column_stack([tl, tr]))
    data.add_covariates(Z)
    return data


@pytest.mark.parametrize("name", list(FITTERS))
def test_the_limit_is_the_packages_on_every_kind_of_row(name):
    fitter, data = FITTERS[name], _every_kind_of_row()
    ridge = find_ridge(fitter, data, [1.0, 1.0, -0.3, -0.3], set())
    assert ridge.failures == 2
    eps, close = (1 / 650, 0.02) if name == "Gompertz" else FAR[name]
    nll = fitter.neg_ll(data, *ridge.path.params(1.0, eps), *ridge.coef)
    assert -float(nll) == pytest.approx(ridge.log_likelihood(eps), abs=close)


# ---------------------------------------------------------------------------
# Whether there is one
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("center", [False, True])
def test_the_allowed_coefficients_are_a_linear_programmes(center):
    # 500 seeded sets of rows, against the largest margin of a linear
    # programme: the same answer, and coefficients that are allowed
    rng = np.random.default_rng(7)
    found = 0
    for i in range(500):
        p, n, m = rng.integers(1, 5), rng.integers(1, 20), rng.integers(0, 9)
        if i % 2:
            shift = rng.uniform(0.0, 2.5)
            P, S = rng.normal(shift, 1, (n, p)), rng.normal(shift, 1, (m, p))
        else:
            P = rng.integers(0, 5, (n, p)) * 1.0
            S = rng.integers(-1, 5, (m, p)) * 1.0
        if center:
            P, S = P - 0.3 * P.mean(0), S - 0.3 * P.mean(0)
        coef = rng.normal(size=p)
        free = [j for j in range(p) if rng.random() > 0.2]
        held = coef.copy()
        held[free] = 0.0
        rows = np.vstack([P, S])
        fit = linprog(
            np.append(np.zeros(len(free)), -1.0),
            A_ub=np.column_stack(
                [-rows[:, free], np.repeat([1.0, 0.0], [n, m])]
            ),
            b_ub=rows @ held,
            bounds=[(None, None)] * len(free) + [(None, 1.0)],
        )
        there = fit.status == 0 and fit.x[-1] > 1e-7
        c = _feasible(P, S, coef, free)
        assert (c is not None) == there, i
        if c is not None:
            found += 1
            assert np.all(P @ c > 0) and np.all(S @ c > -1e-7), i
            np.testing.assert_array_equal(np.delete(c - coef, free), 0.0)
    assert 50 < found < 450


@pytest.mark.parametrize("name", list(FITTERS))
def test_a_fit_with_a_ridge_is_a_local_maximum(name):
    model = _fit_with(name)
    assert model.maximum == "local maximum"
    assert "Maximum             : local -- " in repr(model)


@pytest.mark.parametrize("name", ["Gumbel", "Weibull", "Logistic"])
def test_a_ridge_is_found_from_a_negative_fitted_coefficient(name):
    # The review of #1856: 60 complete failures and two covariates uniform
    # on [0.2, 1.5]. A fitted coefficient is negative, and its covariate
    # effect is not positive at every failure, so a search for the ridge
    # from the fit's coefficients found nothing.
    rng = np.random.default_rng(3)
    Z = rng.uniform(0.2, 1.5, (60, 2))
    x = 10.0 * rng.weibull(2.0, 60)
    model = _quiet(FITTERS[name].fit, x, Z)
    assert np.any(Z[x < x.max()] @ model.params[2:] <= 0)
    ridge = _ridge(model)
    params = *ridge.path.params(x.max(), 1e-16), *ridge.coef
    assert model.model.neg_ll(model.data, *params) < model.neg_ll() - 2.0
    # (the other two end on the boundary of their support, and say so)
    assert model.maximum == (
        "local maximum" if name == "Gumbel" else "unverified"
    )


NO_RIDGE = {
    "a unit alive past the last failure": {"extra": (20.0, [0.0, 1.0], 1)},
    "a failure with no covariate effect": {"extra": (5.0, [0.0, 0.0], 0)},
    "a shape held": {"fixed": {"beta": 2.6}},
    "a scale held": {"fixed": {"alpha": 11.0}},
}


@pytest.mark.parametrize("why", list(NO_RIDGE))
def test_a_fit_without_a_ridge_is_verified(why):
    model = _fit_with("Weibull", **NO_RIDGE[why])
    assert model.maximum == "verified"
    assert "Maximum  " not in repr(model)


def test_a_coefficient_held_can_remove_the_ridge():
    # Held at -0.01, coef_0's share is made up by coef_1 only where that
    # covariate is not 0
    model = _fit_with("Weibull")
    data, held = model.data, [2]
    assert np.any((data.Z_o[:, 1] == 0) & (data.x_o < X_STAR))
    params = np.array(model.params)
    assert find_ridge(model.model, data, params, set(held)) is not None
    params[2] = -0.01
    assert find_ridge(model.model, data, params, set(held)) is None


def test_the_exponential_and_a_users_baseline_say_nothing():
    assert _fit_with("Exponential").maximum == "verified"
    own = sp.CustomDistribution(
        "Weibull",
        lambda x, a, b: (x / a) ** b,
        ["a", "b"],
        ((0, None), (0, None)),
        (0, np.inf),
    )
    d = ah_data()
    model = _quiet(sp.AH(own).fit, **d, init=[11.8, 2.6, 0.08, 0.02])
    assert model.maximum == "verified"


# ---------------------------------------------------------------------------
# What reads ``maximum``
# ---------------------------------------------------------------------------
def test_the_state_is_kept_and_combined():
    model = _fit_with("Weibull")
    again = type(model).from_dict(json_round_trip(model.to_dict()))
    assert again.maximum == "local maximum"
    worse = ["verified", "local maximum", "unverified", "no finite maximum"]
    for i, state in enumerate(worse):
        assert combined_maximum(worse[: i + 1]) == state


def test_a_local_maximum_is_a_fit_a_prior_can_be_made_from():
    # As before: its covariance summarises its data as another fit's does
    model = _fit_with("Weibull")
    assert sp.prior.from_model(model).names[:2] == ["alpha", "beta"]


def test_a_bound_on_a_local_maximum_is_checked_as_on_a_verified_one():
    # The Gompertz keeps its likelihood-ratio bounds, and a check of one
    # would say "model not at a maximum"
    model = _fit_with("Gompertz")
    assert model.maximum == "local maximum"
    check = _quiet(model.bound_check, "coef_0", method="lr")
    assert check.status == ["agrees", "agrees"]


def test_the_wald_bounds_and_the_bootstrap_are_as_of_a_verified_fit():
    model, verified = _fit_with("Weibull"), _fit_with("Weibull")
    verified.maximum = "verified"
    Z = np.array([[0.0, 1.8]])
    for method in ("wald", "bootstrap"):
        said = []
        for m in (model, verified):
            with warnings.catch_warnings(record=True) as record:
                warnings.simplefilter("always")
                kw = {} if method == "wald" else dict(n_boot=10)
                band = m.cb(5.0, Z, method=method, random_state=1, **kw)
            said.append((np.ravel(band).tolist(), len(record)))
        assert said[0][0] == said[1][0]
        if method == "bootstrap":
            assert said[0] == said[1]


# ---------------------------------------------------------------------------
# The warnings
# ---------------------------------------------------------------------------
def _said(call, *args, **kwargs):
    """What a call says of the ridge, and its answer."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        out = call(*args, **kwargs)
    said = [w for w in record if "no highest point" in str(w.message)]
    assert all(w.filename == __file__ for w in said)
    return [str(w.message) for w in said], out


@pytest.mark.parametrize("name", list(FITTERS))
def test_a_fit_with_a_ridge_says_so_once(name):
    (said,), _ = _said(FITTERS[name].fit, **ah_data())
    assert "The fit is a local maximum" in said
    assert "x* = 16.977" in said and "where" in said and "fixed={'" in said


def test_the_fits_warning_says_where_the_ridge_passes_it():
    (said,), _ = _said(sp.WeibullAH.fit, **ah_data())
    assert said == (
        "The likelihood of this fit has no highest point: it rises without "
        "limit as the Weibull baseline concentrates at the last failure, "
        "x* = 16.977 (alpha at x* and beta growing), and is above the fit's "
        "where beta is above about 1e+04. The fit is a local maximum, the "
        "interior estimate; its standard errors and Wald bounds describe "
        "that maximum. Holding beta (fixed={'beta': value}) removes this, "
        "as does a proportional hazards model (WeibullPH)."
    )


def test_an_unverified_fit_with_a_ridge_gives_both_warnings():
    rng = np.random.default_rng(3)
    Z = rng.uniform(0.2, 1.5, (60, 2))
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        model = sp.WeibullAH.fit(10.0 * rng.weibull(2.0, 60), Z)
    said = sorted(str(w.message) for w in record)
    assert model.maximum == "unverified" and len(said) == 2
    assert said[0].startswith("The additive hazards fit ended on the boundary")
    assert "Nor is the fit shown to be a local maximum" in said[1]
    assert _said(model.standard_errors)[0] == []


@pytest.mark.parametrize("why", list(NO_RIDGE))
def test_a_fit_without_a_ridge_says_nothing(why):
    d, given = ah_data(), dict(NO_RIDGE[why])
    if "extra" in given:
        x, Z, c = given.pop("extra")
        d["x"], d["Z"] = np.append(d["x"], x), np.vstack([d["Z"], Z])
        d["c"], d["n"] = np.append(d["c"], c), np.append(d["n"], 1)
    said, model = _said(sp.WeibullAH.fit, **d, **given)
    assert said == [] and _said(model.standard_errors)[0] == []


ROW = np.array([[0.5, 1.0]])
WALD = {
    "covariance": lambda m: m.covariance(),
    "standard_errors": lambda m: m.standard_errors(),
    "robust_standard_errors": lambda m: m.robust_standard_errors(),
    "param_cb": lambda m: m.param_cb("beta"),
    "param_cb robust": lambda m: m.param_cb("beta", robust=True),
    "cb": lambda m: m.cb([3.0, 8.0], ROW),
    "cb robust": lambda m: m.cb([3.0, 8.0], ROW, on="hf", robust=True),
    "quantile_cb": lambda m: m.quantile_cb([0.1, 0.5], ROW),
    "mean_cb": lambda m: m.mean_cb(ROW),
    "rmst_cb": lambda m: m.rmst_cb(10.0, ROW),
    "cs_cb": lambda m: m.cs_cb(2.0, 5.0, ROW),
    "cb_tvc": lambda m: m.cb_tvc([3.0, 8.0], ROW, [0.0]),
}


@pytest.fixture(scope="module")
def weibull():
    return _fit_with("Weibull")


@pytest.mark.parametrize("call", list(WALD))
def test_standard_errors_and_wald_bounds_say_so_once_a_call(weibull, call):
    (said,), out = _said(WALD[call], weibull)
    assert said == (
        "The standard errors and Wald bounds of this model describe a local "
        "maximum of its likelihood, which has no highest point (it is higher "
        "as the baseline concentrates at the last failure, x* = 16.977, "
        "where beta is above about 1e+04)."
    )
    verified = _fit_with("Weibull")
    verified.maximum = "verified"
    quiet, same = _said(WALD[call], verified)
    assert quiet == []
    np.testing.assert_array_equal(out, same)


def test_what_does_not_repeat_the_fits_warning(weibull):
    assert _said(weibull.summary)[0] == []
    assert _said(weibull.summary, robust=True)[0] == []
    assert _said(repr, weibull)[0] == []
    assert _said(weibull.to_dict)[0] == []
    assert _said(lambda: weibull.p_values)[0] == []
    # (no covariance in these)
    assert _said(weibull.sf, 5.0, ROW)[0] == []
    boot = dict(method="bootstrap", n_boot=5, random_state=1)
    assert _said(weibull.cb, 5.0, ROW, **boot)[0] == []


def test_a_restored_model_says_so_in_its_summary_too(weibull):
    # (no fit has said it in this session)
    again = type(weibull).from_dict(json_round_trip(weibull.to_dict()))
    for call in (again.summary, again.standard_errors):
        (said,), _ = _said(call)
        assert "see the model's `maximum`" in said
    assert _said(repr, again)[0] == []


def test_a_competing_risks_model_says_so_once():
    d = ah_data()
    e = np.full(d["x"].size, "a", dtype=object)
    e[np.flatnonzero(d["x"] < X_STAR)[::4]] = "b"
    e[d["c"] == 1] = None
    kw = dict(n=d["n"], model={"a": sp.GumbelAH, "b": sp.ExponentialPH})
    fit = sp.ParametricCompetingRisksRegression.fit
    model = _quiet(fit, d["x"], d["Z"], e, **kw)
    assert model.maximum == "local maximum"
    assert len(_said(model.covariance)[0]) == 1
    assert len(_said(model.standard_errors)[0]) == 1
    assert len(_said(model.cb, 5.0, ROW, on="sf")[0]) == 1
    assert len(_said(model.cb, 5.0, ROW, "a")[0]) == 1
    assert _said(model.summary)[0] == []
