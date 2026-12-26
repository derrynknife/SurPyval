"""Small faults of the parametric additive hazards models (#2043): what is
read at the covariate means of a centred fit, where the effect is 0 but for
its rounding; a hazard just below 0 at the start; and Wald warnings that
came where the bound has nothing to do with a negative hazard, or twice."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests._helpers import no_warnings, quietly
from surpyval.tests.conformance.registry_fixtures import ah_data


@pytest.fixture(scope="module")
def centred():
    return {
        name: quietly(getattr(sp, name).fit, **ah_data(), center=True)
        for name in ("LogNormalAH", "WeibullAH", "NormalAH", "GumbelAH")
    }


def _just_below(model):
    """The covariate means, a last digit off: the effect is about -1e-17."""
    b = model.params[model.k_dist :]
    row = np.nextafter(model.center, -np.inf * np.sign(b))
    assert -1e-15 < (row - model.center) @ b < 0
    return row


def _row_with(model, effect):
    """The row ``[0, z]`` at which ``beta'(Z - center)`` is ``effect``."""
    b, mid = np.asarray(model.params[model.k_dist :]), model.center
    return [0.0, mid[1] + (effect + b[0] * mid[0]) / b[1]]


def _said(call, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = call(*args, **kwargs)
    return [str(w.message) for w in caught], out


# -- an effect negative by rounding alone ----------------------------------


@pytest.mark.parametrize("name", ["LogNormalAH", "WeibullAH"])
def test_along_a_path_at_the_covariate_means(centred, name):
    model = centred[name]
    row, at = _just_below(model), model.center
    t = np.array([0.0, 1e-3, 0.01, 1.0, 9.0])
    paths = (
        sp.StepSchedule.constant,
        lambda z: sp.CovariatePath.from_points([0], [z]),
    )
    for path in paths:
        for fn in ("sf_tvc", "Hf_tvc"):
            got = no_warnings(getattr(model, fn), t, path(row))
            want = getattr(model, fn[:2])(t, at)
            np.testing.assert_allclose(got, want, rtol=1e-9)
        got = no_warnings(model.sf_tvc, 9.0, path(row), given=1e-3)
        want = model.sf(9.0, at) / model.sf(1e-3, at)
        np.testing.assert_allclose(got, want, rtol=1e-9)
        p = [1e-16, 1e-3, 0.5]
        got = no_warnings(model.qf_tvc, p, path(row))
        np.testing.assert_allclose(got, model.qf(p, at), rtol=1e-6)
        got = no_warnings(model.mean_tvc, path(row))
        np.testing.assert_allclose(got, model.mean(at), rtol=1e-9)
        assert np.isfinite(quietly(model.cb_tvc, t, path(row))).all()


@pytest.mark.parametrize("name", ["NormalAH", "GumbelAH", "LogNormalAH"])
def test_a_far_quantile_at_the_covariate_means(centred, name):
    model = centred[name]
    p = [1e-16, 1e-10, 0.5]
    got = no_warnings(model.qf, p, _just_below(model))
    np.testing.assert_array_equal(got, model.qf(p, model.center))
    assert np.isfinite(got).all()
    dist = getattr(sp, name[:-2])
    np.testing.assert_allclose(got[1:], dist.qf(p, *model.params[:2])[1:])


# -- a hazard just below 0 at the start --------------------------------------


@pytest.mark.parametrize("size", [1e-14, 2e-15])
def test_a_hazard_just_below_0_at_the_start_has_no_mean(size):
    held = {"alpha": 8.0, "beta": 1.5}
    model = quietly(sp.WeibullAH.fit, **ah_data(), center=True, fixed=held)
    b = model.params[2:]
    row = model.center - b / (b @ b) * size
    hazard, _ = _said(model.hf, 0.0, row)
    assert "is negative" in hazard[0]
    said, mean = _said(model.mean, row)
    assert np.isnan(mean) and len(said) == 1 and "is negative" in said[0]


def test_a_restricted_mean_to_0_is_0(centred):
    # (the integral to 0 did not end)
    model = centred["NormalAH"]
    row = [0.6, 0.9]
    out = no_warnings(model.rmst, 0.0, row)
    assert out["rmst"] == out["lower"] == out["upper"] == 0.0
    both = quietly(model.rmst_cb, [0.0, 5.0], [row, row])
    np.testing.assert_array_equal(both[0], 0.0)
    np.testing.assert_allclose(both[1:], [model.rmst_cb(5.0, row)], rtol=1e-9)


# -- the Wald warnings -------------------------------------------------------


@pytest.fixture(scope="module")
def dying_away():
    """300 lives of a Weibull of shape 0.6, whose hazard falls to 0 far
    out, with a covariate of no effect."""
    rng = np.random.default_rng(1)
    z = rng.uniform(0, 1, 300)
    x = 5 * rng.weibull(0.6, 300)
    return quietly(sp.WeibullAH.fit, x=x, Z=z[:, None])


def _least_of_draws(model, z, t):
    params, _, cov = model._wald_state(False, None, "wald")
    rng = np.random.default_rng(0)
    a, k, b = rng.multivariate_normal(params, cov, 5000).T[..., None]
    return (k / a * (t / a) ** (k - 1) + b * z).min()


def test_a_hazard_negative_only_after_the_times_asked_is_not_warned_of(
    dying_away,
):
    model, row = dying_away, [0.5]
    # (0 is inside the interval of the effect: the check over all times)
    assert model.param_cb("coef_0")[0] < 0
    t = np.geomspace(1e-6, 20.0, 60)
    assert _least_of_draws(model, 0.5, t) > 0
    no_warnings(model.cb, [1.0, 20.0], row)
    no_warnings(model.cb, 20.0, row, on="hf")
    no_warnings(model.quantile_cb, 0.5, row)
    no_warnings(model.rmst_cb, 20.0, row)
    no_warnings(model.cs_cb, 5.0, 5.0, row)
    # Far enough out it is
    said, _ = _said(model.cb, 1e5, row, on="hf")
    assert len(said) == 1 and "can reach" in said[0]


def test_a_hazard_negative_only_past_every_life_leaves_the_mean(dying_away):
    row = [0.01]
    b, se = dying_away.params[2], dying_away.standard_errors()[2]
    assert 0.01 * (b - 1.96 * se) < 0
    no_warnings(dying_away.mean_cb, row)


def test_a_hazard_negative_only_before_0_leaves_the_restricted_mean():
    # 300 values around 5, some below 0, and a covariate of no effect: at 0
    # the baseline's hazard is well above what the effect can take off
    rng = np.random.default_rng(1)
    z = rng.uniform(0, 1, 300)
    x = rng.normal(5, 4, 300)
    model = quietly(sp.NormalAH.fit, x=x, Z=z[:, None])
    params, _, cov = model._wald_state(False, None, "wald")
    m, s, b = np.random.default_rng(0).multivariate_normal(params, cov, 5000).T
    h0 = np.array([sp.Normal.hf(0.0, *at) for at in zip(m, s)])
    assert np.mean(b < 0) > 0.025 and (h0 + 0.5 * b).min() > 0
    no_warnings(model.rmst_cb, 5.0, [0.5])
    no_warnings(model.rmst, 5.0, [0.5])
    no_warnings(model.rmst_diff, 5.0, [0.5], [0.4])
    # (its least over all times, far before 0, is the effect alone)
    said, _ = _said(model.cb, 4.0, [0.5])
    assert len(said) == 1 and "can reach" in said[0]


def test_rmst_cb_counts_the_rows_negative_after_0(centred):
    model = centred["NormalAH"]
    params, center, cov = model._wald_state(False, None, "wald")
    draws = np.random.default_rng(0).multivariate_normal(params, cov, 4000)
    m, s = draws[:, 0], draws[:, 1]
    h0 = np.array([sp.Normal.hf(0.0, *at) for at in zip(m, s)])
    rows = np.column_stack([np.zeros(7), np.linspace(1.6, 6.4, 7)])
    share = np.mean(h0[:, None] + draws[:, 2:] @ (rows - center).T < 0, axis=0)
    # A 50% bound leaves a quarter of them on a side, a 95% one 2.5%
    for alpha_ci, tail in ((0.5, 0.25), (0.05, 0.025)):
        count = int(np.sum(share > tail))
        assert np.min(np.abs(share - tail)) > 0.03
        said, _ = _said(model.rmst_cb, 5.0, rows, alpha_ci=alpha_ci)
        assert f"at {count} of the 7 covariate rows" in said[0]


def test_an_exact_bound_is_not_warned_of(centred):
    for name in ("NormalAH", "WeibullAH"):
        row = [0.0, 1.8]
        got = no_warnings(centred[name].cs_cb, 0.0, 1.0, row)
        np.testing.assert_array_equal(got, [1.0, 1.0])
        no_warnings(centred[name].rmst, 0.0, [1.0, 1.0])


def test_a_missing_covariance_is_said_once(monkeypatch):
    from surpyval.utils.warnings import warn_no_covariance

    model = quietly(sp.NormalAH.fit, **ah_data())

    def none(*args):
        warn_no_covariance()
        return np.full((4, 4), np.nan)

    monkeypatch.setattr(model, "_observed_covariance", none)
    said, out = _said(model.rmst_cb, 5.0, [1.0, 1.0])
    assert np.isnan(out).all()
    assert len(said) == 1 and "covariance is unavailable" in said[0]


def test_it_says_where_the_estimate_itself_is_negative(centred):
    model, row = centred["WeibullAH"], [0.0, 0.5]
    assert np.isnan(quietly(model.hf, 0.5, row))
    said, out = _said(model.cs_cb, 6.0, 4.0, row)
    assert np.isfinite(out).all() and len(said) == 1
    assert "(at 1 of them it is negative at the estimate itself)" in said[0]
    # (an effect above 0, by as much as row [0, 1.8] had before #2190)
    inside = _row_with(model, 5.17e-3)
    said, out = _said(model.cs_cb, 6.0, 4.0, inside)
    assert np.isfinite(out).all()
    assert "estimate itself" not in " ".join(said)
