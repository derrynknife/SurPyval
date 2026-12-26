"""Tests for the Royston-Parmar flexible parametric model."""

import json

import numpy as np
import pytest

import surpyval as surv
from surpyval import LogNormal, RoystonParmar, Weibull
from surpyval.tests._helpers import no_warnings


def test_df1_hazard_scale_is_weibull():
    np.random.seed(0)
    x = Weibull.random(800, 10.0, 1.8)
    rp = RoystonParmar.fit(x, df=1, scale="hazard")
    wb = Weibull.fit(x)
    t = np.array([2.0, 6.0, 12.0, 20.0, 30.0])
    assert np.allclose(rp.sf(t), wb.sf(t), atol=3e-3)


def test_df1_normal_scale_is_lognormal():
    np.random.seed(1)
    x = LogNormal.random(800, 2.0, 0.5)
    rp = RoystonParmar.fit(x, df=1, scale="normal")
    ln = LogNormal.fit(x)
    t = np.array([3.0, 6.0, 10.0, 18.0])
    assert np.allclose(rp.sf(t), ln.sf(t), atol=5e-3)


def test_flexible_shape_beats_weibull_by_aic():
    # A bimodal mixture no single Weibull can fit; more spline df should win.
    np.random.seed(2)
    x = np.concatenate(
        [Weibull.random(400, 3, 5), Weibull.random(400, 30, 1.2)]
    )
    aic = {d: RoystonParmar.fit(x, df=d).aic() for d in (1, 2, 3, 4)}
    assert min(aic, key=aic.get) > 1  # a flexible df beats the Weibull (df=1)
    assert aic[3] < aic[1] - 50  # and by a clear margin


@pytest.mark.parametrize("scale", ["hazard", "odds", "normal"])
def test_all_scales_give_valid_survival(scale):
    np.random.seed(3)
    x = Weibull.random(500, 10.0, 1.6)
    rp = RoystonParmar.fit(x, df=3, scale=scale)
    t = np.linspace(0.5, 40, 200)
    s = rp.sf(t)
    assert np.all(s <= 1.0 + 1e-9) and np.all(s >= -1e-9)
    assert np.all(np.diff(s) <= 1e-9)  # monotone non-increasing


def test_function_identities():
    np.random.seed(4)
    x = Weibull.random(500, 10.0, 1.8)
    rp = RoystonParmar.fit(x, df=3)
    t = np.array([3.0, 8.0, 15.0])
    assert np.allclose(rp.Hf(t), -np.log(rp.sf(t)))
    assert np.allclose(rp.hf(t), rp.df(t) / rp.sf(t))
    assert np.allclose(rp.ff(t), 1.0 - rp.sf(t))


def test_qf_inverts_ff():
    np.random.seed(5)
    x = Weibull.random(500, 10.0, 1.8)
    rp = RoystonParmar.fit(x, df=3)
    for q in (0.1, 0.5, 0.9):
        t = rp.qf(q)
        assert float(rp.ff(np.array([t]))[0]) == pytest.approx(q, abs=1e-4)


def test_mean_matches_survival_integral():
    np.random.seed(6)
    x = Weibull.random(600, 10.0, 1.8)
    rp = RoystonParmar.fit(x, df=3)
    wb = Weibull.fit(x)
    assert rp.mean() == pytest.approx(float(wb.mean()), rel=0.05)


def test_cb_band_brackets_and_valid():
    np.random.seed(7)
    x = Weibull.random(400, 10.0, 1.8)
    rp = RoystonParmar.fit(x, df=3)
    t = np.linspace(1, 30, 20)
    band = rp.cb(t, on="sf")
    point = rp.sf(t)
    assert np.all(band[:, 0] <= point + 1e-9)
    assert np.all(point <= band[:, 1] + 1e-9)
    assert np.all(band >= -1e-9) and np.all(band <= 1 + 1e-9)


def test_extrapolates_linearly_beyond_boundary_knots():
    # Beyond the upper boundary knot log H is linear in log t (Weibull tail),
    # so its second derivative in log-time is ~0.
    np.random.seed(8)
    x = Weibull.random(500, 10.0, 1.8)
    rp = RoystonParmar.fit(x, df=3, scale="hazard")
    far = np.exp(rp.knots[-1] + np.array([1.0, 1.5, 2.0]))
    logH = np.log(rp.Hf(far))
    second_diff = np.diff(np.diff(logH))
    assert np.all(np.abs(second_diff) < 1e-6)


def test_right_censoring_and_truncation():
    np.random.seed(9)
    x = Weibull.random(500, 12.0, 1.5)
    c = (x > 20).astype(int)
    xc = np.minimum(x, 20.0)
    rp = RoystonParmar.fit(xc, c=c, df=3)
    assert rp.n_events == int((c == 0).sum())
    tl = np.full_like(x, x.min() / 2.0)
    rp_t = RoystonParmar.fit(x, tl=tl, df=2)
    assert np.isfinite(rp_t._neg_ll)


def test_serialisation_round_trip():
    np.random.seed(10)
    x = Weibull.random(400, 10.0, 1.8)
    rp = RoystonParmar.fit(x, df=3, scale="odds")
    restored = surv.from_dict(json.loads(json.dumps(rp.to_dict())))
    assert type(restored).__name__ == "RoystonParmarModel"
    t = np.array([4.0, 10.0, 20.0])
    assert np.allclose(rp.sf(t), restored.sf(t))
    assert restored.scale == "odds"
    assert np.allclose(restored.knots, rp.knots)


def test_explicit_knots():
    np.random.seed(11)
    x = Weibull.random(300, 10.0, 1.8)
    knots = np.log(np.array([1.0, 8.0, 30.0]))  # 1 internal knot
    rp = RoystonParmar.fit(x, knots=knots)
    assert np.allclose(rp.knots, knots)
    assert rp.k == 3


def test_guards():
    x = Weibull.random(100, 10.0, 1.8)
    with pytest.raises(ValueError, match="'scale' must be one of"):
        RoystonParmar.fit(x, scale="weird")
    with pytest.raises(ValueError, match="positive"):
        RoystonParmar.fit(np.array([-1.0, 2.0, 3.0]))
    # Right-censored-only data is not identifiable.
    with pytest.raises(ValueError, match="event"):
        RoystonParmar.fit(np.array([1.0, 2.0, 3.0]), c=np.array([1, 1, 1]))


def test_left_censoring_recovers_baseline():
    # Left-censoring a chunk of the smallest times should still recover a
    # baseline close to fitting the fully-observed data.
    np.random.seed(20)
    x = Weibull.random(800, 10.0, 1.8)
    thresh = 4.0
    c = np.where(x < thresh, -1, 0)
    xc = np.where(x < thresh, thresh, x)
    rp = RoystonParmar.fit(xc, c=c, df=3)
    full = RoystonParmar.fit(x, df=3)
    t = np.array([6.0, 10.0, 16.0, 24.0])
    assert np.allclose(rp.sf(t), full.sf(t), atol=4e-2)


def test_interval_censoring_recovers_baseline():
    # Round each event down/up to an inspection grid: interval-censored data
    # should recover a survival curve close to the exact-data fit.
    np.random.seed(21)
    x = Weibull.random(800, 10.0, 1.6)
    grid = np.arange(0.0, 60.0, 2.0)
    idx = np.searchsorted(grid, x)
    xl = grid[idx - 1]
    xr = grid[idx]
    keep = xl > 0
    rp = RoystonParmar.fit(xl=xl[keep], xr=xr[keep], df=3)
    full = RoystonParmar.fit(x[keep], df=3)
    t = np.array([6.0, 10.0, 16.0, 24.0])
    assert np.allclose(rp.sf(t), full.sf(t), atol=4e-2)
    assert rp.n_events == 0  # all interval-censored


def test_right_truncation_correction():
    # Right-truncated sampling (only failures before ``tr`` are seen) is
    # corrected by conditioning on T <= tr; the fit should be finite and the
    # correction should move the estimate relative to ignoring truncation.
    np.random.seed(22)
    x = Weibull.random(2000, 10.0, 1.8)
    tr_val = 12.0
    seen = x <= tr_val
    xs = x[seen]
    corrected = RoystonParmar.fit(xs, tr=tr_val, df=2, scale="hazard")
    naive = RoystonParmar.fit(xs, df=2, scale="hazard")
    full = RoystonParmar.fit(x, df=2, scale="hazard")
    assert np.isfinite(corrected._neg_ll)
    # The truncation-corrected mean should sit closer to the true full-data
    # mean than the biased naive fit that ignores the sampling.
    assert abs(corrected.mean() - full.mean()) < abs(
        naive.mean() - full.mean()
    )


def test_mixed_censoring_and_truncation_fits():
    # A single dataset combining observed, right-, left- and interval-censored
    # rows with left-truncation must fit and give a valid survival curve.
    np.random.seed(23)
    base = Weibull.random(600, 10.0, 1.6)
    x_list: list = []
    c_list: list = []
    for v in base:
        if v < 3.0:  # left-censored
            x_list.append(3.0)
            c_list.append(-1)
        elif v > 25.0:  # right-censored
            x_list.append(25.0)
            c_list.append(1)
        elif 8.0 < v < 12.0:  # interval-censored into a coarse window
            x_list.append([8.0, 12.0])
            c_list.append(2)
        else:  # exactly observed
            x_list.append(float(v))
            c_list.append(0)
    rp = RoystonParmar.fit(x=x_list, c=c_list, tl=1.0, df=2)
    assert np.isfinite(rp._neg_ll)
    t = np.array([2.0, 5.0, 10.0, 20.0])
    s = rp.sf(t)
    assert np.all((s >= 0) & (s <= 1))
    assert np.all(np.diff(s) <= 1e-9)


# ---------------------------------------------------------------------------
# #415: one-sided bounds are the matching end of the band.
# ---------------------------------------------------------------------------


# -- #415: Royston-Parmar one-sided bounds ----------------------------------
@pytest.fixture(scope="module")
def royston_parmar():
    np.random.seed(6)
    x = surv.Weibull.random(150, 10, 1.6)
    return surv.RoystonParmar.fit(x, df=2)


@pytest.mark.parametrize("on", ["sf", "ff", "Hf"])
def test_royston_parmar_one_sided_is_the_matching_end(royston_parmar, on):
    # bound='lower' on ff and Hf returned the upper end (ff(10) = 0.436:
    # two-sided at 0.1 [0.291, 0.615], lower at 0.05 0.615).
    model = royston_parmar
    x = np.array([4.0, 10.0, 20.0])
    two = model.cb(x, on=on, alpha_ci=0.1)
    est = getattr(model, on)(x)
    assert np.all(two[:, 0] < est) and np.all(est < two[:, 1])
    for k, side in enumerate(("lower", "upper")):
        np.testing.assert_allclose(
            model.cb(x, on=on, alpha_ci=0.05, bound=side),
            two[:, k],
            rtol=1e-12,
        )


def test_royston_parmar_refuses_an_unknown_bound(royston_parmar):
    # bound='both' was taken as 'upper'.
    with pytest.raises(ValueError, match="bound"):
        royston_parmar.cb(10.0, bound="both")


# ---------------------------------------------------------------------------
# Edges.
# ---------------------------------------------------------------------------


W, E, G = surv.Weibull, surv.Exponential, surv.Geometric


def test_royston_parmar_edges():
    np.random.seed(1)
    model = surv.RoystonParmar.fit(W.random(50, 10, 2))
    assert no_warnings(model.sf, -1.0) == 1.0
    assert no_warnings(model.hf, 0.0) == 0.0
    assert no_warnings(model.df, np.array([-1.0, 0.0]))[0] == 0.0


# ---------------------------------------------------------------------------
# #274: Royston-Parmar keeps the best finite optimiser result
# and validates knot placement.
# ---------------------------------------------------------------------------


class TestRoystonParmarGuards:
    def test_double_truncation_returns_finite_model(self):
        # 274: the unguarded BFGS polish used to replace the finite
        # Nelder-Mead result with NaN on doubly-truncated data.
        np.random.seed(21)
        t = 10 * np.random.weibull(2, 20000)
        x = t[(t > 3) & (t < 15)][:2000]
        m = RoystonParmar.fit(x=x, tl=3, tr=15, df=1)
        assert np.isfinite(m.neg_ll())
        sf10 = float(np.ravel(m.sf(10))[0])
        # True Weibull(10, 2) survival at 10 is exp(-1).
        assert sf10 == pytest.approx(np.exp(-1), abs=0.05)

    def test_too_few_distinct_events_raises(self):
        # 274: one event + censored rows at the default df=3 used to
        # return a silent NaN model.
        with pytest.raises(ValueError, match="distinct event times"):
            RoystonParmar.fit(x=[5.0, 6.0, 7.0, 8.0], c=[0, 1, 1, 1])

    def test_tied_events_raise_instead_of_nan(self):
        with pytest.raises(ValueError, match="distinct event times|distinct"):
            RoystonParmar.fit(x=[1.0] * 10 + [2.0] * 10, df=3)


def test_605_covariance_is_a_method():
    x = Weibull.random(80, 10, 2, random_state=0)
    model = RoystonParmar.fit(x, df=2)
    cov = model.covariance()
    assert type(cov) is np.ndarray and cov.shape == (3, 3)
    # The attribute's spelling, deprecated in v0.23, is gone
    with pytest.raises(TypeError):
        model.covariance[0, 0]
    restored = surv.from_dict(json.loads(json.dumps(model.to_dict())))
    np.testing.assert_array_equal(restored.covariance(), cov)


def test_595_qf_is_exact_at_the_edges_and_in_the_tails():
    # df=1 on the hazard scale is a Weibull, whose quantile is closed
    # form: log x = (log(-log(1 - p)) - gamma_0) / gamma_1. A brentq on
    # sf per probability lost precision where sf rounds to 1 (3e-5
    # relative at p = 1e-12), and gave 1.1e-9 at p = 0 and 1.7e10 at
    # p = 1 (the ends of its bracket) for 0 and inf.
    x = Weibull.random(200, 10, 1.7, random_state=1)
    model = RoystonParmar.fit(x, df=1)
    g0, g1 = model.params
    p = np.array([1e-12, 1e-6, 0.003, 0.5, 0.999, 1 - 1e-9])
    exact = np.exp((np.log(-np.log1p(-p)) - g0) / g1)
    np.testing.assert_allclose(model.qf(p), exact, rtol=1e-13)
    assert model.qf(0.0) == 0.0
    assert model.qf(1.0) == np.inf
    assert np.isnan(model.qf(np.nan))


@pytest.mark.parametrize("scale", ["hazard", "odds", "normal"])
def test_595_qf_solves_every_probability_at_once(scale, monkeypatch):
    # Inside the knots the spline is solved for all probabilities
    # together: a few dozen basis evaluations for 2000 draws, where a
    # brentq per draw made ~30,000 (1-3 s); each quantile still inverts
    # ff to the last digits.
    from surpyval.univariate.parametric import royston_parmar as module

    x = Weibull.random(200, 10, 1.7, random_state=1)
    model = RoystonParmar.fit(x, df=3, scale=scale)
    calls = []
    basis = module.rcs_basis
    monkeypatch.setattr(
        module, "rcs_basis", lambda *a: calls.append(1) or basis(*a)
    )
    draws = model.random(2000, random_state=3)
    assert len(calls) < 100
    monkeypatch.undo()
    p = np.linspace(0.01, 0.99, 99)
    np.testing.assert_allclose(model.ff(model.qf(p)), p, rtol=1e-12)
    assert np.all(np.isfinite(draws)) and np.all(draws > 0)


@pytest.mark.parametrize("scale", ["hazard", "odds", "normal"])
def test_746_Hf_bounds_at_the_origin_are_plus_zero(scale):
    # The survival band is 1 there, and -log(1) was -0.0 (#746).
    x = Weibull.random(50, 10, 2, random_state=1)
    rp = RoystonParmar.fit(x, df=1, scale=scale)
    for bound in ("lower", "upper"):
        b = rp.cb([1e-300], on="Hf", bound=bound)
        assert np.all(b == 0) and not np.any(np.signbit(b))


@pytest.mark.parametrize("scale", ["hazard", "odds", "normal"])
def test_760_bounds_at_and_before_the_origin_and_at_infinity(scale):
    # cb(0, on="Hf") was [0, nan]: the spline is in log x, which is -inf
    # at 0. The band is now sf's own edge values: 1 at and before 0, 0 at
    # infinity, on every function and side, with no warning (#760).
    x = Weibull.random(50, 10, 2, random_state=1)
    rp = RoystonParmar.fit(x, df=2, scale=scale)
    t = [0.0, -1.0, np.inf]
    want = {
        "sf": [1.0, 1.0, 0.0],
        "ff": [0.0, 0.0, 1.0],
        "Hf": [0.0, 0.0, np.inf],
    }
    for on, w in want.items():
        two = no_warnings(rp.cb, t, on=on)
        np.testing.assert_array_equal(two, np.column_stack([w, w]))
        assert not np.any(np.signbit(two))
        for bound in ("lower", "upper"):
            one = no_warnings(rp.cb, t, on=on, bound=bound)
            np.testing.assert_array_equal(one, w)
    np.testing.assert_array_equal(rp.cb(0, on="Hf"), [0.0, 0.0])
    assert np.all(np.isnan(rp.cb([np.nan], on="Hf")))
    assert no_warnings(rp.Hf, np.inf) == np.inf


@pytest.mark.parametrize("beta", [0.5, 1.0, 2.0])
def test_777_hf_at_infinity_and_in_the_tail_is_the_weibulls(beta):
    # hf was df / sf, 0/0 at infinity and wherever both underflow in the
    # tail (nan, with a warning). With one degree of freedom on the
    # hazard scale the model is a Weibull: its hazard, to the limit.
    x = Weibull.random(50, 10, 2, random_state=1)
    rp = RoystonParmar.fit(x, df=1, scale="hazard")
    alpha = 10.0
    rp.params = np.array([-beta * np.log(alpha), beta])
    t = np.array([5.0, 1e4, 1e300, np.inf])
    got = no_warnings(rp.hf, t)
    want = Weibull.hf(t, alpha, beta)
    np.testing.assert_allclose(got, want, rtol=1e-12)
    assert no_warnings(rp.hf, np.inf) == pytest.approx(want[-1], rel=1e-12)


@pytest.mark.parametrize("scale", ["hazard", "odds", "normal"])
def test_777_hf_at_infinity_is_its_limit(scale):
    # Beyond the last knot the spline is linear in log x; the hazard's
    # limit there: inf for a hazard-scale slope above 1, else 0 (#777).
    x = Weibull.random(50, 10, 2, random_state=1)
    rp = RoystonParmar.fit(x, df=2, scale=scale)
    tail = no_warnings(rp.hf, [1e30, np.inf])
    assert tail[1] == (np.inf if scale == "hazard" else 0.0)
    assert np.isfinite(tail[0]) and tail[0] > 0
    t = np.array([3.0, 8.0, 15.0])
    np.testing.assert_allclose(rp.hf(t), rp.df(t) / rp.sf(t), rtol=1e-12)


def test_issue_1602_royston_parmar_refuses_an_infinite_exact_time():
    # It ended "optimisation failed to find a finite likelihood".
    import surpyval as sp

    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, np.inf]
    with pytest.raises(ValueError, match="must be finite in 'x'"):
        sp.RoystonParmar.fit(x)


def test_issue_1610_fit_from_df_takes_the_splines_df():
    """``fit_from_df``'s DataFrame argument is named ``df``, as the
    spline's degrees of freedom are in ``fit``: with the DataFrame given
    first, ``df=`` is the spline's, and the two entry points agree. The
    DataFrame by keyword still works."""
    import pandas as pd

    x = surv.Weibull.random(120, 10.0, 1.5, random_state=1610)
    frame = pd.DataFrame({"x": x})
    for dof in (1, 2, 4):
        from_frame = surv.RoystonParmar.fit_from_df(frame, x_col="x", df=dof)
        from_arrays = surv.RoystonParmar.fit(x, df=dof)
        assert from_frame.params.size == dof + 1
        np.testing.assert_array_equal(from_frame.params, from_arrays.params)
    np.testing.assert_array_equal(
        surv.RoystonParmar.fit_from_df(df=frame, x_col="x").params,
        surv.RoystonParmar.fit(x).params,
    )
    with pytest.raises(ValueError, match="needs the DataFrame"):
        surv.RoystonParmar.fit_from_df(x_col="x")
    with pytest.raises(ValueError, match="must be a pandas DataFrame"):
        surv.RoystonParmar.fit_from_df(df=3, x_col="x")


@pytest.mark.parametrize("df", [2, 3, 4])
def test_the_knots_count_events_that_share_a_time(df):
    # As flexsurv places them (``quantile`` of the log time of every
    # uncensored row) and as RoystonParmarRegression does. On the breast
    # cancer data of flexsurv's own tests (299 events at 270 times; not
    # kept here) the regression's fits on knots placed so have the
    # log-likelihoods those tests expect: -788.981902 on the odds scale
    # and -792.863798 on the hazard scale, one interior knot
    from surpyval.datasets import load_rossi_static
    from surpyval.univariate.regression.royston_parmar_regression import (
        regression_knots,
    )

    data = load_rossi_static()
    x, c = data["week"].to_numpy(float), 1 - data["arrest"].to_numpy()
    seen = np.log(x[c == 0])
    assert np.unique(seen).size < seen.size
    want = np.quantile(seen, np.linspace(0, 1, df + 1))
    rows = RoystonParmar.fit(x, c=c, df=df)
    np.testing.assert_allclose(rows.knots, want, rtol=1e-14)
    # the same data as counts
    at, n = np.unique(np.column_stack([x, c]), axis=0, return_counts=True)
    counted = RoystonParmar.fit(at[:, 0], c=at[:, 1], n=n, df=df)
    np.testing.assert_allclose(counted.knots, want, rtol=1e-14)
    Z = data[["fin"]].to_numpy(float)
    beside = regression_knots(x, Z, c, None, None, df)
    np.testing.assert_allclose(beside, want, rtol=1e-14)


def test_the_knots_of_intervals_count_each_of_them():
    # No event seen exactly: the ends of the intervals, n times each
    x, n = [[1.0, 2.0], [2.0, 5.0], [5.0, 9.0], [9.0, 14.0]], [9, 1, 2, 3]
    ends = np.log(np.concatenate([np.repeat(np.array(x), n, axis=0)]))
    model = RoystonParmar.fit(x, c=[2] * 4, n=n, df=2)
    want = np.quantile(ends.ravel(), [0, 0.5, 1])
    np.testing.assert_allclose(model.knots, want, rtol=1e-14)
