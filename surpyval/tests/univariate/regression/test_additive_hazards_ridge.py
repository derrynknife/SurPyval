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
    "LogLogistic": sp.AH(sp.LogLogistic),
    "GumbelLEV": sp.AH(sp.GumbelLEV),
    "InverseGaussian": sp.AH(sp.InverseGaussian),
    "BirnbaumSaunders": sp.AH(sp.BirnbaumSaunders),
    "ExpoWeibull": sp.AH(sp.ExpoWeibull),
    "GeneralizedGamma": sp.AH(sp.GeneralizedGamma),
    "GeneralizedF": sp.AH(sp.GeneralizedF),
}
#: Baselines whose fit to the fixture runs off, and so is not verified:
#: only the limit of their likelihood is tested on it.
RUN_OFF = ("ExpoWeibull", "GeneralizedGamma", "GeneralizedF")
FITTED = [name for name in FITTERS if name not in RUN_OFF]
#: A spread at which each baseline is at its limit in doubles, and how
#: close its log-likelihood then is to the limit's. (A Gamma's mean,
#: alpha / beta, is x* to 1e-16 of it, and a Gompertz's cumulative hazard
#: overflows past a shape of 709 / x*.)
FAR = {name: (1e-8, 1e-6) for name in FITTERS}
FAR["Gamma"] = FAR["InverseGaussian"] = (1e-6, 1e-4)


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
@pytest.mark.parametrize("name", [k for k in FITTED if k != "Gompertz"])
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
    ridge = find_ridge(
        fitter, data, [1.0] * fitter.k_dist + [-0.3, -0.3], set()
    )
    assert ridge.failures == 2
    eps, close = (1 / 650, 0.02) if name == "Gompertz" else FAR[name]
    nll = fitter.neg_ll(data, *ridge.path.params(1.0, eps), *ridge.coef)
    assert -float(nll) == pytest.approx(ridge.log_likelihood(eps), abs=close)


@pytest.mark.parametrize("left", [False, True])
@pytest.mark.parametrize("name", list(FITTERS))
def test_the_limit_is_a_model_where_the_last_failures_effect_is_negative(
    name, left
):
    # 40 units with a positive covariate effect but for the last failure's.
    # The search for the coefficients took that unit's own cumulative
    # hazard below 0 (to -6.5 on a Weibull), where the likelihood is nan.
    # And one more known to have failed by then, of a lower effect still
    rng = np.random.default_rng(0)
    z = rng.uniform(0.2, 2.0, 40)
    x = (8.0 * rng.weibull(2.0, 40) + 0.4).round(2)
    last = int(np.argmax(x))
    z[last] = -rng.uniform(0.5, 6.0)
    c = np.zeros(40, dtype=int)
    if left:
        x, z, c = np.append(x, x[last]), np.append(z, -9.0), np.append(c, -1)
    data = SurpyvalData(x, c)
    data.add_covariates(z[:, None])
    fitter = FITTERS[name]
    k = fitter.k_dist
    ridge = find_ridge(fitter, data, [1.0] * k + [0.1], set())
    lowest = np.min(z[x == x[last]])
    assert ridge.path.H + x[last] * lowest * ridge.coef[0] >= 0
    eps, close = (x[last] / 650, 0.02) if name == "Gompertz" else FAR[name]
    nll = fitter.neg_ll(data, *ridge.path.params(x[last], eps), *ridge.coef)
    assert -float(nll) == pytest.approx(ridge.log_likelihood(eps), abs=close)
    # Held where it does so, there is a ridge still, of a height not known
    held = find_ridge(fitter, data, [1.0] * k + [2.0], {k})
    assert np.isnan(held.level) and held.coef[0] == 2.0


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


@pytest.mark.parametrize("name", FITTED)
def test_a_fit_with_a_ridge_is_a_local_maximum(name):
    model = _fit_with(name)
    assert model.maximum == "local maximum"
    assert (
        "Maximum             : local. The likelihood has no highest point"
    ) in repr(model)


def _on_the_unit_interval():
    # 60 lives between 0 and 1, of a hazard that a covariate adds to
    rng = np.random.default_rng(3)
    z = rng.uniform(0.2, 1.5, 60)
    x = np.minimum(rng.beta(3, 2, 60), rng.exponential(1 / (0.8 * z)))
    return x, z[:, None]


def test_a_beta_baseline_has_a_ridge():
    x, Z = _on_the_unit_interval()
    model = _quiet(sp.AH(sp.Beta).fit, x, Z)
    ridge = _ridge(model)
    nll = [
        float(
            model.model.neg_ll(
                model.data, *ridge.path.params(x.max(), e), *ridge.coef
            )
        )
        for e in (1e-4, 1e-5)
    ]
    assert nll[0] - nll[1] == pytest.approx(np.log(10.0), abs=1e-3)
    assert -nll[1] == pytest.approx(ridge.log_likelihood(1e-5), abs=1e-3)
    assert model.maximum == "local maximum"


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
    assert model.maximum == "local maximum"
    # (the Weibull ends on the boundary of its support, and says so)
    assert (model.held_at is not None) == (name == "Weibull")


NO_RIDGE = {
    "a unit alive past the last failure": {"extra": (20.0, [0.0, 1.0], 1)},
    "a failure with no covariate effect": {"extra": (5.0, [0.0, 0.0], 0)},
    "a shape held": {"fixed": {"beta": 2.6}},
    "a scale held": {"fixed": {"alpha": 11.0}},
}


@pytest.mark.parametrize("why", list(NO_RIDGE))
def test_a_fit_without_a_ridge_is_verified(why):
    model = _fit_with("Weibull", **NO_RIDGE[why])
    assert model.maximum == "not proven"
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
    assert model.maximum == "not proven"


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
    # (a check would say "model not at a maximum", or "not confirmed" where
    # a refit of its own is one: here at the upper bound)
    model = _fit_with("Gompertz")
    assert model.maximum == "local maximum"
    check = _quiet(model.bound_check, "coef_0", method="wald")
    assert check.maximum[1] == "local maximum"
    assert check.status == ["", ""]
    assert min(check.drop) > 0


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
