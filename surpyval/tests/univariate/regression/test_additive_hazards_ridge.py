"""The ridge along which a parametric additive hazards likelihood is
unbounded: the baseline concentrating at the last failure, the
coefficients refitted (``additive_hazards._ridge``).

The data are the conformance registry's additive hazards fixture: 32
units, 27 failures and 5 right-censored, two covariates that add hazard,
and the largest observation, x* = 16.977, a failure. The deviances along
the ridge are checked against a closed form written out here for the
Weibull baseline, and against the model's own likelihood for the others.
"""

import warnings

import numpy as np
import pytest
from scipy.stats import chi2

import surpyval as sp
from surpyval.tests.conformance.registry_fixtures import ah_data
from surpyval.univariate.regression._likelihood_ratio import (
    RegressionLikelihoodRatio,
)
from surpyval.univariate.regression.additive_hazards._ridge import (
    find_ridge,
)

X_STAR = 16.977
Z_PAST = np.array([[0.0, 1.8]])
SIX = (
    "WeibullAH",
    "LogNormalAH",
    "NormalAH",
    "GumbelAH",
    "LogisticAH",
    "GammaAH",
)


def _fit(name, **kwargs):
    d = ah_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return getattr(sp, name).fit(
            d["x"], d["Z"], c=d["c"], n=d["n"], **kwargs
        )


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


#: The deviance from the fit along alpha = x*, beta growing, the
#: coefficients refitted: about -2 log beta far out.
WEIBULL_TABLE = (
    (3e3, 3.68),
    (1e4, 1.27),
    (1e5, -3.33),
    (1e6, -7.94),
    (1e8, -17.15),
    (1e12, -35.57),
)


def test_the_closed_form_is_the_models_likelihood():
    model = _fit("WeibullAH")
    alpha, beta, *coef = model.params
    ours = _weibull_nll(alpha, beta, np.array(coef))
    theirs = float(sp.WeibullAH.neg_ll(model.data, *model.params))
    assert ours == pytest.approx(theirs, rel=1e-12)


def test_the_weibull_ridge_table_in_closed_form():
    model = _fit("WeibullAH")
    nll_hat = _weibull_nll(*model.params[:2], np.array(model.params[2:]))
    coef = np.array(model.params[2:])
    for beta, deviance in WEIBULL_TABLE:
        coef, nll = _weibull_refit(X_STAR, beta, coef)
        assert 2.0 * (nll - nll_hat) == pytest.approx(deviance, abs=5e-3)


def test_the_package_follows_the_closed_form_ridge():
    # The ridge's own points (the spread 1/beta), each against the closed
    # form at the same baseline
    model = _fit("WeibullAH")
    ridge = find_ridge(sp.WeibullAH, model.data, model.params, set())
    nll_hat = _weibull_nll(*model.params[:2], np.array(model.params[2:]))
    by_beta = {round(theta[1]): (theta, d) for _, theta, d in ridge.points}
    for beta, _ in WEIBULL_TABLE[1:]:
        theta, d = by_beta[round(beta)]
        assert theta[0] == X_STAR
        coef, nll = _weibull_refit(X_STAR, beta, np.array(theta[2:]))
        assert d == pytest.approx(2.0 * (nll - nll_hat), abs=1e-6)
        np.testing.assert_allclose(theta[2:], coef, rtol=1e-7)
    # Far out the likelihood is far above the fit's
    assert ridge.far_deviance < -400


def test_the_witness_on_the_ridge_is_inside_the_95_percent_region():
    model = _fit("WeibullAH")
    nll_hat = _weibull_nll(*model.params[:2], np.array(model.params[2:]))
    coef, nll = _weibull_refit(X_STAR, 3000.0, np.array(model.params[2:]))
    # (the witness's coefficients, to the precision they were given)
    np.testing.assert_allclose(coef, [0.0924174, 0.0829356], atol=1e-7)
    deviance = 2.0 * (nll - nll_hat)
    assert deviance == pytest.approx(3.680, abs=5e-4)
    assert deviance < chi2.isf(0.05, 1)
    # The cumulative hazard from 20 to 22 there is e^777.5, so the
    # survival over that window is 0 in doubles
    top, bottom = 3000.0 * np.log(np.array([22.0, 20.0]) / X_STAR)
    log_window = top + np.log1p(-np.exp(bottom - top))
    assert log_window == pytest.approx(777.5, abs=0.1)
    assert np.exp(-np.exp(min(log_window, 709.0))) == 0.0


# ---------------------------------------------------------------------------
# The other baselines, on the model's own likelihood
# ---------------------------------------------------------------------------
S = (1e2, 1e3, 1e4, 1e5, 1e6)
RIDGE_TABLES = {
    "LogNormalAH": (
        lambda s: (np.log(X_STAR), 1.0 / s),
        (10.51, 5.95, 1.35, -3.25, -7.86),
    ),
    "NormalAH": (
        lambda s: (X_STAR, 10.0 / s),
        (7.99, 3.41, -1.20, -5.80, -10.41),
    ),
    "GumbelAH": (
        lambda s: (X_STAR, 10.0 / s),
        (7.62, 3.04, -1.57, -6.17, -10.78),
    ),
    "LogisticAH": (
        lambda s: (X_STAR, 10.0 / s),
        (7.11, 2.55, -2.05, -6.66, -11.26),
    ),
    # Falling more slowly (as half the log of the shape), but falling
    "GammaAH": (
        lambda s: (s, s / X_STAR),
        (9.18, 12.54, 10.34, 8.07, 5.78),
    ),
}


@pytest.mark.parametrize("name", sorted(RIDGE_TABLES))
def test_the_ridge_table_of_each_baseline(name):
    model = _fit(name)
    fitter = getattr(sp, name)
    ridge = find_ridge(fitter, model.data, model.params, set())
    assert ridge is not None and ridge.x_star == X_STAR
    assert ridge.far_deviance < -40
    baseline, table = RIDGE_TABLES[name]
    start = None
    for s, deviance in zip(S, table):
        theta, d = ridge.refit(baseline(s), start)
        start = theta
        assert d == pytest.approx(deviance, abs=5e-3)


# ---------------------------------------------------------------------------
# The fit
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", SIX)
def test_a_fit_on_the_ridge_warns_it_is_a_local_maximum(name):
    d = ah_data()
    with pytest.warns(UserWarning, match="local maximum") as record:
        model = getattr(sp, name).fit(d["x"], d["Z"], c=d["c"], n=d["n"])
    (said,) = [w for w in record if "local maximum" in str(w.message)]
    message = str(said.message)
    assert "x* = 16.977" in message and "Smith 1985" in message
    assert "fixed=" in message
    # The fit is kept: the local maximum it is
    assert model.maximum == "verified"


def _ridge_warnings(fit):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        fit()
    return [w for w in record if "local maximum" in str(w.message)]


def _fit_with(name, extra=None, **kwargs):
    """A fit to the fixture, with the row ``extra`` (x, Z, c) added."""
    d = ah_data()
    x, Z, c, n = d["x"], d["Z"], d["c"], d["n"]
    if extra is not None:
        x = np.append(x, extra[0])
        Z = np.vstack([Z, extra[1]])
        c = np.append(c, extra[2])
        n = np.append(n, 1)
    return getattr(sp, name).fit(x, Z, c=c, n=n, **kwargs)


def test_the_exponential_baseline_has_no_ridge():
    model = _fit("ExponentialAH")
    fitter = sp.ExponentialAH
    assert find_ridge(fitter, model.data, model.params, set()) is None
    assert not _ridge_warnings(lambda: _fit_with("ExponentialAH"))


def test_a_unit_alive_past_the_last_failure_removes_the_ridge():
    # Its survival would fall to 0 as the baseline concentrates
    extra = (20.0, [0.0, 1.0], 1)
    assert not _ridge_warnings(lambda: _fit_with("WeibullAH", extra))


def test_a_held_shape_removes_the_ridge():
    fixed = {"beta": 2.6}
    assert not _ridge_warnings(lambda: _fit_with("WeibullAH", fixed=fixed))


# ---------------------------------------------------------------------------
# The likelihood-ratio bounds
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("threads", [1, 4])
def test_window_survival_past_the_last_failure_reaches_zero(threads):
    # Along the ridge the survival from 20 to 22 runs to 0 while the
    # likelihood rises without limit (the witness above is inside the 95%
    # region already): 0 on any number of BLAS threads (the search from
    # the fit alone gave 2.2e-75 at 95%, and 1.6e-166 or 0 at 99%
    # one-sided as the threads went)
    threadpoolctl = pytest.importorskip("threadpoolctl")
    with threadpoolctl.threadpool_limits(limits=threads):
        model = _fit("WeibullAH")
        with pytest.warns(RuntimeWarning, match="ridge"):
            two_sided = model.cs_cb(
                20.0, 2.0, Z_PAST, method="lr", alpha_ci=0.05
            )
        with pytest.warns(RuntimeWarning, match="ridge"):
            lower = model.cs_cb(
                20.0, 2.0, Z_PAST, method="lr", alpha_ci=0.01, bound="lower"
            )
    assert np.ravel(two_sided)[0] == 0.0
    assert float(np.ravel(two_sided)[1]) == pytest.approx(0.0843, abs=1e-4)
    assert float(np.ravel(lower)[0]) == 0.0


@pytest.mark.parametrize("on", ["sf", "ff", "Hf", "hf"])
def test_only_the_sides_past_the_last_failure_move(monkeypatch, on):
    # Before x* the ridge leaves a function at values that depend on the
    # coefficients, not at an edge: the bounds at 5 and 16 are the
    # search's, to the last digit. Past it (18) the side the ridge runs
    # to is the edge of the range; the other side is the search's.
    times = [5.0, 16.0, 18.0]
    model = _fit("WeibullAH")
    with pytest.warns(RuntimeWarning, match="1 of the 3 values"):
        with_ridge = model.cb(times, Z_PAST, on=on, method="lr")
    monkeypatch.setattr(
        RegressionLikelihoodRatio, "_lr_ridge", lambda self: None
    )
    without = _fit("WeibullAH").cb(times, Z_PAST, on=on, method="lr")
    np.testing.assert_array_equal(with_ridge[:2], without[:2])
    side, edge = {"sf": (0, 0.0), "ff": (1, 1.0)}.get(on, (1, np.inf))
    assert with_ridge[2, side] == edge and without[2, side] != edge
    assert with_ridge[2, 1 - side] == without[2, 1 - side]


def test_a_survival_before_the_last_failure_does_not_move(monkeypatch):
    # An 80-unit fit whose ridge enters the 95% region only at a shape of
    # about 1e10: its band before x* = 22.6 is the search's, with no
    # warning; past x* the survival's lower bound is 0
    rng = np.random.default_rng(3)
    Z = rng.uniform(0, 1, size=(80, 1))
    x = rng.weibull(1.5, 80) * 10.0 / (1.0 + Z[:, 0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.WeibullAH.fit(x, Z=Z)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        band = model.cb([2.0, 8.0], [0.5], method="lr")
    assert not [w for w in record if "ridge" in str(w.message)]
    with pytest.warns(RuntimeWarning, match="edge of the function's range"):
        past = model.cb(30.0, [0.5], method="lr")
    assert np.ravel(past)[0] == 0.0
    monkeypatch.setattr(
        RegressionLikelihoodRatio, "_lr_ridge", lambda self: None
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        again = sp.WeibullAH.fit(x, Z=Z).cb([2.0, 8.0], [0.5], method="lr")
    np.testing.assert_array_equal(band, again)


def test_the_shape_runs_to_its_edge_along_the_ridge_at_a_small_level():
    model = _fit("WeibullAH")
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        interval = model.param_cb("beta", alpha_ci=1e-10, method="lr")
    assert interval[1] == np.inf
    (said,) = [w for w in record if "upper bound on 'beta'" in str(w.message)]
    assert "unbounded" in str(said.message)
    assert "fixed={'beta': value}" in str(said.message)


def test_the_shape_keeps_its_first_crossing_before_the_ridge():
    # At 95% the profile crosses the critical value at 14.43, long before
    # the ridge enters the region (a shape of about 3000): that side is
    # the first crossing on the estimate's side, unchanged
    model = _fit("WeibullAH")
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        interval = model.param_cb("beta", alpha_ci=0.05, method="lr")
    assert interval[1] == pytest.approx(14.4268, abs=1e-3)
    assert not [w for w in record if "ridge" in str(w.message)]
