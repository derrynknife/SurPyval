"""The likelihood-ratio and path-bootstrap bounds of the Wiener and gamma
process models (#1633), checked against their definitions.

- Likelihood ratio (Meeker & Escobar 1998, section 8.3 and Appendix B):
  a parameter's interval is ``{value : D(value) <= c}``, ``D`` the
  profile deviance and ``c`` the chi-squared(1) critical value. For the
  plain Wiener process the profiles are closed form (the increments
  ``dy ~ Normal(mu dt, sigma**2 dt)``): ``mu_hat`` does not depend on
  ``sigma``, so ``D(sigma) = n (r - 1 - log r)`` with ``r = sigma_hat**2
  / sigma**2``, and ``sigma**2(mu) = mean((dy - mu dt)**2 / dt)``, so
  ``D(mu) = n log(sigma**2(mu) / sigma_hat**2)``. For the plain gamma
  process ``beta`` given ``alpha`` is ``alpha sum(dt) / sum(dy)``, so
  ``D(alpha)`` is closed form too. With stress the Wiener process's
  ``mu`` and ``sigma`` are closed form given the clock, so ``D(gamma)``
  is a one-line function of the clock. A bound on ``sf`` at a time is the
  extreme over the region: at each of its ends the deviance minimised
  with ``Hf`` held there (an independent constrained minimisation) is
  ``c``.
- Path bootstrap (Davison & Hinkley 1997, section 3.8): a refit is the
  public fit to the drawn paths, a path drawn twice being two units; the
  percentile interval is read from those refits.
"""

import pickle
import warnings

import numpy as np
import pytest
from scipy.optimize import brentq, minimize
from scipy.special import erfcx, gammaln
from scipy.stats import chi2, norm

from surpyval._bootstrap import Resample, percentile_interval
from surpyval.degradation import (
    GammaProcess,
    GammaProcessModel,
    WienerProcess,
    WienerProcessModel,
)
from surpyval.degradation import _process_bounds as pb
from surpyval.tests._ratio_reference import furthest
from surpyval.utils.no_maximum import fit_anyway

CRIT = chi2.ppf(0.95, 1)
T = np.tile(np.arange(0, 110, 10.0), 5)
UNITS = np.repeat(np.arange(5), 11)


def _wiener():
    rng = np.random.default_rng(1)
    steps = rng.normal(0.5 * 10, 1.0 * np.sqrt(10), size=(5, 10))
    y = np.hstack([np.r_[0.0, np.cumsum(s)] for s in steps])
    return y, np.full(50, 10.0), steps.ravel()


def _gamma():
    rng = np.random.default_rng(1)
    steps = rng.gamma(shape=2.0 * 10, scale=0.25, size=(5, 10))
    y = np.hstack([np.r_[0.0, np.cumsum(s)] for s in steps])
    return y, np.full(50, 10.0), steps.ravel()


def test_wiener_drift_profile_is_the_closed_form():
    y, dt, dy = _wiener()
    model = WienerProcess.fit(T, y, UNITS, threshold=100)
    n = dy.size
    mu = dy.sum() / dt.sum()
    s2 = np.mean((dy - mu * dt) ** 2 / dt)

    def D(m):
        return n * np.log(np.mean((dy - m * dt) ** 2 / dt) / s2) - CRIT

    lo, hi = brentq(D, mu - 1, mu, xtol=1e-14), brentq(D, mu, mu + 1)
    np.testing.assert_allclose(
        model.param_cb("mu", method="lr"), [lo, hi], rtol=1e-7
    )
    # one side at alpha is the two-sided end at 2 alpha
    one = model.param_cb("mu", alpha_ci=0.05, bound="lower", method="lr")
    two = model.param_cb("mu", alpha_ci=0.10, method="lr")
    assert float(np.ravel(one)[0]) == pytest.approx(two[0], rel=1e-7)


def test_wiener_diffusion_profile_is_the_closed_form():
    y, dt, dy = _wiener()
    model = WienerProcess.fit(T, y, UNITS, threshold=100)
    n = dy.size
    s2 = model.sigma**2

    def D(sigma):
        r = s2 / sigma**2
        return n * (r - 1 - np.log(r)) - CRIT

    s = model.sigma
    lo, hi = brentq(D, s / 2, s, xtol=1e-14), brentq(D, s, 2 * s)
    np.testing.assert_allclose(
        model.param_cb("sigma", method="lr"), [lo, hi], rtol=1e-7
    )


def test_gamma_shape_profile_is_the_closed_form():
    y, dt, dy = _gamma()
    model = GammaProcess.fit(T, y, UNITS, threshold=100)

    def ll(alpha):
        beta = alpha * dt.sum() / dy.sum()
        k = alpha * dt
        return np.sum(
            k * np.log(beta) + (k - 1) * np.log(dy) - beta * dy - gammaln(k)
        )

    top = ll(model.alpha)

    def D(alpha):
        return 2 * (top - ll(alpha)) - CRIT

    a = model.alpha
    lo, hi = brentq(D, a / 4, a, xtol=1e-14), brentq(D, a, 4 * a)
    np.testing.assert_allclose(
        model.param_cb("alpha", method="lr"), [lo, hi], rtol=1e-6
    )


def _stressed():
    """Six units at three stresses, each on the clock ``exp(0.5 (z -
    2))``."""
    rng = np.random.default_rng(3)
    z_unit = np.repeat([1.0, 2.0, 3.0], 2)
    t, y, i, Z = [], [], [], []
    for u, z in enumerate(z_unit):
        times = np.arange(0, 110, 10.0)
        tau = np.diff(times) * np.exp(0.5 * (z - 2.0))
        steps = rng.normal(0.5 * tau, np.sqrt(tau))
        t.append(times)
        y.append(np.r_[0.0, np.cumsum(steps)])
        i.append(np.full(times.size, u))
        Z.append(np.full(times.size, z))
    return [np.concatenate(a) for a in (t, y, i, Z)]


def test_wiener_stress_coefficient_profile_is_the_closed_form():
    t, y, i, Z = _stressed()
    model = WienerProcess.fit(t, y, i, threshold=100, Z=Z)
    dt = np.concatenate([np.diff(t[i == u]) for u in range(6)])
    dy = np.concatenate([np.diff(y[i == u]) for u in range(6)])
    z = np.concatenate([Z[i == u][1:] for u in range(6)])
    zc = z - float(np.ravel(model.stress_ref)[0])

    def neg_profile(g):
        dtau = dt * np.exp(g * zc)
        mu = dy.sum() / dtau.sum()
        s2 = np.mean((dy - mu * dtau) ** 2 / dtau)
        return 0.5 * (np.sum(np.log(dtau)) + dy.size * np.log(s2))

    g = float(model.gamma[0])
    top = neg_profile(g)

    def D(gg):
        return 2 * (neg_profile(gg) - top) - CRIT

    lo, hi = brentq(D, g - 3, g, xtol=1e-14), brentq(D, g, g + 3)
    name = model.covariance_names[2]
    np.testing.assert_allclose(
        model.param_cb(name, method="lr"), [lo, hi], rtol=1e-6
    )


@pytest.mark.parametrize("fitter", [WienerProcess, GammaProcess])
def test_sf_bound_ends_are_where_the_constrained_deviance_is_critical(
    fitter,
):
    y = (_wiener if fitter is WienerProcess else _gamma)()[0]
    model = fitter.fit(T, y, UNITS, threshold=100)
    x = 200.0
    neg_ll, _ = model._likelihood
    v_hat = model._to_search(model._estimates(), None)
    top = neg_ll(v_hat)

    def log_H(v):
        # v in the fit's coordinates: mu (or log alpha), log sigma (log beta)
        if fitter is WienerProcess:
            other = WienerProcessModel(v[0], np.exp(v[1]), 100.0)
        else:
            other = GammaProcessModel(np.exp(v[0]), np.exp(v[1]), 100.0)
        return float(np.log(other.Hf([x])[0]))

    lo, hi = model.cb([x], on="sf", method="lr")[0]
    assert lo < model.sf([x])[0] < hi
    for end in (lo, hi):
        target = np.log(-np.log(end))
        res = minimize(
            lambda v: 2 * (neg_ll(v) - top),
            v_hat,
            method="SLSQP",
            constraints={"type": "eq", "fun": lambda v: log_H(v) - target},
            options={"ftol": 1e-12, "maxiter": 500},
        )
        assert res.fun == pytest.approx(CRIT, abs=2e-3)
    # the band on ff is the same, mapped
    np.testing.assert_allclose(
        model.cb([x], on="ff", method="lr")[0], [1 - hi, 1 - lo], rtol=1e-6
    )


def test_cb_edges_are_the_estimate_and_a_missing_time_is_nan():
    y = _wiener()[0]
    model = WienerProcess.fit(T, y, UNITS, threshold=100)
    for method in ("lr", "bootstrap"):
        out = model.cb([0.0, np.nan], method=method, n_boot=20, random_state=1)
        np.testing.assert_array_equal(out[0], [1.0, 1.0])
        assert np.isnan(out[1]).all()


def test_a_path_refit_is_the_fit_to_the_drawn_paths():
    y, dt, dy = _wiener()
    model = WienerProcess.fit(T, y, UNITS, threshold=100)
    rs = pb.refit_bounds(model).resampling()
    drawn = np.array([0, 0, 3, 4, 4])
    fit = rs.refit(Resample(np.bincount(drawn, minlength=5), drawn))
    paths = dy.reshape(5, 10)[drawn]
    # the closed form over the drawn paths, path 0 and path 4 twice each
    mu = paths.sum() / (10.0 * paths.size)
    assert fit.mu == pytest.approx(mu, rel=1e-12)
    rows = np.concatenate([np.flatnonzero(UNITS == k) for k in drawn])
    ids = np.repeat(np.arange(5), 11)
    public = WienerProcess.fit(T[rows], y[rows], ids, threshold=100)
    np.testing.assert_allclose(fit.params, public.params, rtol=1e-12)


def test_bootstrap_is_the_percentile_interval_of_the_refits():
    y = _gamma()[0]
    model = GammaProcess.fit(T, y, UNITS, threshold=100)
    out = model.param_cb("beta", method="bootstrap", n_boot=30, random_state=2)
    fits = pb.refit_bounds(model).refits(30, 2)
    draws = np.array([f.beta for f in fits.fits])
    np.testing.assert_allclose(
        out, percentile_interval(draws, 0.05, "two-sided", model.beta)
    )
    bca = model.param_cb("beta", method="bca", n_boot=30, random_state=2)
    assert bca.shape == (2,) and np.isfinite(bca).all()


@pytest.mark.parametrize("method", ["lr", "bootstrap", "bca"])
def test_a_model_without_its_data_offers_wald_alone(method):
    y = _wiener()[0]
    model = WienerProcess.fit(T, y, UNITS, threshold=100)
    restored = WienerProcessModel.from_dict(model.to_dict())
    with pytest.raises(ValueError, match="method='wald'"):
        restored.param_cb("mu", method=method)
    with pytest.raises(ValueError, match="method='wald'"):
        restored.cb([200.0], method=method)
    np.testing.assert_allclose(
        restored.param_cb("mu"), model.param_cb("mu"), rtol=1e-12
    )
    built = WienerProcessModel(0.5, 1.0, threshold=100)
    with pytest.raises(ValueError, match="refit"):
        built.param_cb("mu", method=method)


def test_a_pickled_model_keeps_its_data_and_its_bounds():
    y = _wiener()[0]
    model = WienerProcess.fit(T, y, UNITS, threshold=100)
    lr = model.param_cb("mu", method="lr")
    boot = model.cb([200.0], method="bootstrap", n_boot=20, random_state=1)
    back = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(back.param_cb("mu", method="lr"), lr)
    np.testing.assert_array_equal(
        back.cb([200.0], method="bootstrap", n_boot=20, random_state=1), boot
    )


def test_no_finite_maximum_is_refused():
    # every increment proportional to its step: no finite maximum. (Fitted
    # all the same, as a bootstrap does; refused otherwise.)
    y = 0.5 * T
    with fit_anyway(), pytest.warns(UserWarning):
        model = GammaProcess.fit(T, y, UNITS, threshold=100)
    assert model.maximum == "no finite maximum"
    for method in ("lr", "bootstrap"):
        with pytest.raises(ValueError, match="finite maximum"):
            model.param_cb("alpha", method=method)


def test_a_stressed_refit_keeps_the_reference_stress():
    # unbalanced stresses: each resample's mean stress differs from the
    # fit's, and mu is the drift at the fit's reference
    t, y, i, Z = _stressed()
    keep = np.isin(i, [0, 2, 3, 4, 5, 5])
    model = WienerProcess.fit(
        t[keep], y[keep], i[keep], threshold=100, Z=Z[keep]
    )
    fits = pb.refit_bounds(model).refits(10, 1)
    for fit in fits.fits:
        np.testing.assert_array_equal(fit.stress_ref, model.stress_ref)
    rs = pb.refit_bounds(model).resampling()
    drawn = np.array([0, 0, 1, 2, 3])
    fit = rs.refit(Resample(np.bincount(drawn, minlength=5), drawn))
    labels = np.unique(i[keep])
    rows = np.concatenate(
        [np.flatnonzero(i[keep] == labels[k]) for k in drawn]
    )
    ids = np.concatenate(
        [np.full((i[keep] == labels[k]).sum(), j) for j, k in enumerate(drawn)]
    )
    public = WienerProcess.fit(
        t[keep][rows],
        y[keep][rows],
        ids,
        threshold=100,
        Z=Z[keep][rows],
        stress_ref=model.stress_ref,
    )
    np.testing.assert_allclose(
        fit._estimates(), public._estimates(), rtol=1e-9
    )


def test_the_bounds_use_the_data_as_fitted():
    y = _wiener()[0].copy()
    model = WienerProcess.fit(T, y, UNITS, threshold=100)
    lr = model.param_cb("mu", method="lr")
    y *= 2.0
    back = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(back.param_cb("mu", method="lr"), lr)


def test_the_search_may_try_a_spread_whose_square_is_no_float():
    # Two noisy units: the likelihood-ratio search tried spreads near 0,
    # where 2 mu D / sigma ** 2 was a division by zero (#1602). The bounds
    # are the extremes of ff over the region, by a general optimiser.
    rng = np.random.default_rng(7)
    units, readings = int(rng.integers(2, 6)), int(rng.integers(3, 9))
    mu, spread = rng.choice([0.05, 0.5, 5.0]), rng.choice([0.05, 0.5, 3.0])
    t = np.tile(np.arange(readings + 1.0) * 10, units)
    steps = [
        rng.normal(mu * 10, spread * np.sqrt(10), readings)
        for _ in range(units)
    ]
    y = np.hstack([np.r_[0.0, np.cumsum(s)] for s in steps])
    distance = mu * readings * 16
    model = WienerProcess.fit(
        t, y, np.repeat(np.arange(units), readings + 1), threshold=distance
    )
    dy, q = np.concatenate(steps), 0.2 * float(model.qf(0.5))

    def neg_ll(v):
        return dy.size * np.log(v[1]) + np.sum((dy - 10 * v[0]) ** 2) / (
            20 * v[1] ** 2
        )

    def log_odds(v):
        root = v[1] * np.sqrt(q)
        a, b = (v[0] * q - distance) / root, (v[0] * q + distance) / root
        F = norm.cdf(a) + np.exp(-(a**2) / 2) * erfcx(b / np.sqrt(2)) / 2
        # (moved off 0, whose size the optimiser cannot use)
        return 20 + np.log(max(F, 1e-300) / max(1 - F, 1e-300))

    got = model.cb(q, on="ff", alpha_ci=0.2, method="lr")
    for end, side in zip(got, (-1, 1)):
        odds = furthest(
            neg_ll,
            [model.mu, model.sigma],
            [(None, None), (0, None)],
            log_odds,
            chi2.ppf(0.8, 1),
            side,
        )
        assert end == pytest.approx(1 / (1 + np.exp(20 - odds)), rel=1e-3)


@pytest.mark.parametrize("sigma", [1e-200, 1e-160, 1e160, 1e200])
def test_a_spread_whose_square_is_no_float(sigma):
    model = WienerProcessModel(0.5, sigma, threshold=100)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ff = model.ff([100.0, 300.0])
        assert not np.any(np.isnan(model.df([100.0, 300.0])))
    # (a line that reaches 100 at 200, or noise that is there at once)
    np.testing.assert_allclose(ff, [0.0, 1.0] if sigma < 1 else [1.0, 1.0])


def test_few_units_are_few_paths_to_draw():
    rng = np.random.default_rng(3)
    for units, warned in ((4, True), (12, False)):
        t = np.tile(np.arange(6.0) * 10, units)
        y = np.hstack(
            [np.r_[0.0, np.cumsum(rng.normal(5, 1, 5))] for _ in range(units)]
        )
        model = WienerProcess.fit(
            t, y, np.repeat(np.arange(units), 6), threshold=100
        )
        for call in (
            lambda m: m.quantile_cb(0.1, method="bootstrap", n_boot=20),
            lambda m: m.param_cb("mu", method="bca", n_boot=20),
        ):
            with warnings.catch_warnings(record=True) as said:
                warnings.simplefilter("always")
                call(model)
            about = [w for w in said if f"there are {units}" in str(w.message)]
            assert len(about) == warned
