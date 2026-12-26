"""The bounds of Lin and Ying's additive hazards model on the curve it
predicts, its quantiles and its coefficients.

The variance of the predicted cumulative hazard is checked against its
definition, one term an event (Lin and Ying 1994, section 3), summed here in
the open, and without covariate effects against the Nelson-Aalen
estimate's."""

import pickle
import warnings

import numpy as np
import pytest
from scipy.stats import norm

from surpyval import AdditiveHazards
from surpyval._bootstrap import Resampling

HOW = {"alpha_ci": 0.1, "n_boot": 39, "random_state": 3}


def _lives(n=120, seed=1994):
    """Rates of 0.05 + 0.05 z1 + 0.06 z2, censored uniformly on (5, 25), in
    time order, with ties."""
    rng = np.random.default_rng(seed)
    Z = np.column_stack([np.arange(n) % 2, rng.uniform(0, 1, n)])
    x = rng.exponential(size=n) / (0.05 + Z @ [0.05, 0.06])
    end = rng.uniform(5, 25, n)
    c = (x > end).astype(int)
    x = np.round(np.minimum(x, end), 1) + 0.1
    order = np.argsort(x)
    return x[order], Z[order], c[order]


def _by_definition(x, Z, c, t, z):
    """``(H(t | z), its standard error)``, the integrals summed over the
    intervals between the exit times."""
    ends = np.unique(np.r_[0.0, x])
    A, b, q = np.zeros((2, 2)), np.zeros(2), np.zeros(2)
    for low, high in zip(ends[:-1], ends[1:]):
        at_risk = Z[x >= high]
        apart = at_risk - at_risk.mean(axis=0)
        A += apart.T @ apart * (high - low)
        within = np.clip(t - low, 0, high - low)
        q += (z - at_risk.mean(axis=0)) * within
    events = np.flatnonzero(c == 0)
    means = np.array([Z[x >= x[i]].mean(axis=0) for i in events])
    b = np.sum(Z[events] - means, axis=0)
    jumps = np.array([1 / np.sum(x >= x[i]) for i in events])
    jumps = jumps * (x[events] <= t)
    each = jumps + (Z[events] - means) @ np.linalg.solve(A, q)
    return jumps.sum() + q @ np.linalg.solve(A, b), np.sqrt(np.sum(each**2))


def test_the_wald_bounds_by_definition():
    x, Z, c = _lives()
    model = AdditiveHazards.fit(x, Z, c=c)
    z0 = np.array([1.0, 0.5])
    t = np.array([0.05, 2.0, 7.33, 15.0, x.max()])
    H, se = np.array([_by_definition(x, Z, c, s, z0) for s in t]).T
    np.testing.assert_allclose(model.Hf(t, z0), H, rtol=1e-10)
    z = norm.ppf(0.95)
    log_log = H[:, None] * np.exp(np.outer(se / H, [-z, z]))
    np.testing.assert_allclose(
        model.cb(t, z0, on="Hf", alpha_ci=0.1, bound_type="log-log"),
        log_log,
        rtol=1e-9,
    )
    # the default: the lower end of H itself, and the upper one of log-log,
    # held where H is below z standard errors
    low = np.maximum(H - z * se, 0)
    high = np.where(H < z * se, np.e * z * se, log_log[:, 1])
    np.testing.assert_allclose(
        model.cb(t, z0, on="Hf", alpha_ci=0.1),
        np.c_[low, high],
        rtol=1e-9,
        atol=1e-12,
    )
    plain = np.exp(-H)[:, None] * (1 + np.outer(se, [-z, z]))
    np.testing.assert_allclose(
        model.cb(t, z0, alpha_ci=0.1, bound_type="plain"),
        np.clip(plain, 0, 1),
        rtol=1e-9,
    )
    # one side at a time, and the sides of ff
    sf = model.cb(t, z0, alpha_ci=0.1)
    np.testing.assert_allclose(
        model.cb(t, z0, alpha_ci=0.05, bound="lower"), sf[:, 0]
    )
    np.testing.assert_allclose(
        model.cb(t, z0, on="ff", alpha_ci=0.05, bound="upper"), 1 - sf[:, 0]
    )


def test_a_curve_held_at_its_maximum():
    # a row whose estimated hazard falls: the bounds are the maximum's
    x, Z, c = _lives()
    model = AdditiveHazards.fit(x, Z, c=c)
    z0 = np.array([-3.0, 0.0])
    grid = np.linspace(0.5, x.max(), 400)
    H = model.Hf(grid, z0)
    raw = np.array([_by_definition(x, Z, c, s, z0)[0] for s in grid])
    held = np.flatnonzero((raw < H - 1e-6) & (H > 0))
    assert held.size
    t = grid[held[0]]
    # (it is at an event time, where the estimate jumps)
    top = max(x[x <= t], key=lambda s: _by_definition(x, Z, c, s, z0)[0])
    np.testing.assert_allclose(model.cb(t, z0), model.cb(top, z0))
    still = grid[H == 0]
    assert still.size
    # (no bound on its logarithm there: from 0 to z standard errors, and to e
    # times as many by default)
    se = model._hazard_with_se(still[-1:], z0[None, :])[1][0]
    far = norm.isf(0.025) * se
    assert 0 < np.exp(-np.e * far) < 1
    for scale, end in (({}, np.e * far), ({"bound_type": "log-log"}, far)):
        np.testing.assert_allclose(
            model.cb(still[-1], z0, **scale), [np.exp(-end), 1.0]
        )


def test_the_quantiles_invert_the_curve_s_bounds():
    x, Z, c = _lives()
    model = AdditiveHazards.fit(x, Z, c=c)
    z0 = np.array([1.0, 0.5])
    p = np.array([0.1, 0.3, 0.5])
    ends = model.quantile_cb(p, z0)
    for k, side in enumerate(("lower", "upper")):
        at = model.cb(ends[:, k], z0, alpha_ci=0.025, bound=side)
        before = model.cb(ends[:, k] - 1e-6, z0, alpha_ci=0.025, bound=side)
        assert np.all(at <= 1 - p + 1e-9)
        assert np.all(before >= 1 - p - 1e-6)
    assert np.all((ends[:, 0] <= model.qf(p, z0)))
    assert np.all((model.qf(p, z0) <= ends[:, 1]))
    np.testing.assert_allclose(
        model.quantile_cb(p, z0, alpha_ci=0.025, bound="upper"), ends[:, 1]
    )
    # a fraction the data do not reach
    assert np.isnan(model.quantile_cb(0.999, z0)[1])


def test_the_bootstrap_by_hand():
    x, Z, c = _lives()
    model = AdditiveHazards.fit(x, Z, c=c)
    z0, t = np.array([1.0, 0.5]), np.array([1.0, 5.0, 10.0])
    plan = Resampling(np.ones(x.size), lambda r: r)
    rng = np.random.default_rng(3)
    curves, lives, slopes = [], [], []
    for _ in range(39):
        k = plan.draw(rng).drawn
        fit = AdditiveHazards.fit(x[k], Z[k], c=c[k])
        curves.append(fit.sf(t, z0))
        lives.append(fit.qf([0.2, 0.5], z0))
        slopes.append(fit.beta[0])
    want = np.quantile(curves, [0.05, 0.95], axis=0, method="weibull").T
    got = model.cb(t, z0, method="bootstrap", **HOW)
    np.testing.assert_allclose(got, want, rtol=1e-9)
    want = np.quantile(lives, [0.05, 0.95], axis=0, method="weibull").T
    got = model.quantile_cb([0.2, 0.5], z0, method="bootstrap", **HOW)
    np.testing.assert_allclose(got, want, rtol=1e-9)
    got = model.param_cb("coef_0", method="bootstrap", **HOW)
    np.testing.assert_allclose(
        got, np.quantile(slopes, [0.05, 0.95], method="weibull")
    )


def test_the_coefficients():
    x, Z, c = _lives()
    model = AdditiveHazards.fit(x, Z, c=c)
    table = model.summary()
    for k, name in enumerate(model.parameter_names):
        np.testing.assert_allclose(
            model.param_cb(name),
            table.iloc[k][["coef lower 95%", "coef upper 95%"]].astype(float),
        )
    low, high = model.param_cb("coef_0", method="bca", **HOW)
    assert low < model.beta[0] < high


def test_what_is_refused():
    x, Z, c = _lives()
    model = AdditiveHazards.fit(x, Z, c=c)
    z0 = np.array([1.0, 0.5])
    for call in (
        lambda: model.cb(3.0, z0, method="lr"),
        lambda: model.quantile_cb(0.5, z0, method="lr"),
        lambda: model.param_cb("coef_0", method="lr"),
    ):
        with pytest.raises(ValueError, match="has no likelihood"):
            call()
    with pytest.raises(ValueError, match="jackknife, which is inconsistent"):
        model.quantile_cb(0.5, z0, method="bca")
    with pytest.raises(ValueError, match="n_boot"):
        model.cb(3.0, z0, n_boot=50)
    with pytest.warns(UserWarning, match="no unit of the data is at risk"):
        assert np.all(np.isnan(model.cb(x.max() + 1, z0)))
    back = AdditiveHazards.fit(x, Z, c=c).to_dict()
    back = type(model).from_dict(back)
    np.testing.assert_allclose(
        back.param_cb("coef_0"), model.param_cb("coef_0")
    )
    with pytest.raises(ValueError, match="Refit the model to its data"):
        back.cb(3.0, z0)
    penalised = AdditiveHazards.fit(x, Z, c=c, penalizer=0.1)
    with pytest.raises(ValueError, match="penalised"):
        penalised.cb(3.0, z0)


def test_the_kept_refits_are_not_pickled():
    x, Z, c = _lives()
    model = AdditiveHazards.fit(x, Z, c=c)
    z0 = np.array([1.0, 0.5])
    first = model.cb(3.0, z0, method="bootstrap", **HOW)
    model.param_cb("coef_0", method="bootstrap", **HOW)
    again = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(
        again.cb(3.0, z0, method="bootstrap", **HOW), first
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        np.testing.assert_array_equal(again.cb(3.0, z0), model.cb(3.0, z0))
