"""
Tests for truncation handling in the univariate parametric regression
fitters: proportional hazards, proportional odds, accelerated failure time
and accelerated life (parameter substitution).

With covariates fixed at zero the regression term ``phi(Z) = exp(beta'Z)``
collapses to one, so each model must reproduce the truncation-corrected
baseline fit produced by the plain parametric distribution. This anchors
the regression likelihoods to SurPyval's known-correct base implementation.
"""

import re
import warnings
from types import SimpleNamespace

import autograd.numpy as anp
import numpy as np
import pytest
from autograd import grad
from scipy.optimize import minimize

import surpyval as surv
from surpyval import (
    ExponentialPH,
    LogNormalPH,
    LogNormalPO,
    Weibull,
    WeibullAFT,
    WeibullPH,
    WeibullPO,
)
from surpyval.tests._helpers import weibull_ph_data
from surpyval.univariate.regression import (
    AFT,
    AcceleratedLife,
    _along_a_coefficient,
    _every_peak,
    _fit_skeleton,
    _rare_groups,
)
from surpyval.univariate.regression._every_peak import knows_the_ends
from surpyval.univariate.regression._second_peak import higher_peak, in_logs
from surpyval.univariate.regression.accelerated_life import Power
from surpyval.utils.no_maximum import quiet_maximum_warnings


def _left_truncated_data(seed=0, n=1000, alpha=10.0, beta=2.0, tl=3.0):
    rng = np.random.default_rng(seed)
    x = alpha * rng.weibull(beta, n)
    x = x[x > tl]
    t = np.column_stack([np.full(x.size, tl), np.full(x.size, np.inf)])
    Z = np.zeros((x.size, 1))
    return x, Z, t, tl


@pytest.mark.parametrize("fitter", [WeibullPH, WeibullPO, AFT(Weibull)])
def test_left_truncation_matches_baseline(fitter):
    # phi(0) = 1, so the regression fit must equal the truncated baseline.
    x, Z, t, tl = _left_truncated_data()
    baseline = Weibull.fit(x=x, tl=tl)
    # A column of zeros determines no coefficient: it is aliased (#476).
    with pytest.warns(UserWarning, match=r"column\(s\) 0 of Z cannot"):
        model = fitter.fit(x=x, Z=Z, t=t)

    assert np.allclose(model.params[:2], baseline.params, atol=1e-2)
    assert np.isnan(model.params[2:]).all()


@pytest.mark.parametrize("fitter", [WeibullPH, WeibullPO, AFT(Weibull)])
def test_truncation_changes_estimate(fitter):
    # Ignoring left truncation biases the scale upward; correcting for it
    # must pull the estimate back toward the truth.
    x, Z, t, tl = _left_truncated_data()
    truncated = fitter.fit(x=x, Z=Z, t=t)
    naive = fitter.fit(x=x, Z=Z)

    assert not np.allclose(truncated.params[:2], naive.params[:2], atol=1e-2)
    # Truncation-corrected scale should be the smaller (less biased) one.
    assert truncated.params[0] < naive.params[0]


def _exp_ph_left_truncated_with_covariate(
    seed=0, n=8000, rate=0.05, coef=0.9, tl=8.0
):
    # Simulate ExponentialPH: hazard = rate*exp(coef*Z), then keep only x > tl.
    # High-hazard (large exp(coef*Z)) units fail earlier, so they are dropped
    # more often -- the retained sample is selection-biased in Z. Exponential
    # is used (over Weibull) because its regression MLE is convex and platform
    # stable, so the recovery assertion cannot flake on a bad local optimum.
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, 1))
    phi = np.exp(Z[:, 0] * coef)
    x = rng.exponential(1.0 / (rate * phi))
    keep = x > tl
    x, Z = x[keep], Z[keep]
    t = np.column_stack([np.full(x.size, tl), np.full(x.size, np.inf)])
    return x, Z, t, (rate, coef)


def test_left_truncation_recovers_covariate_effect():
    # The zero-covariate tests above only check that the correction reduces to
    # the baseline. This checks the harder property: with a genuine covariate
    # effect the per-row correction must use each row's OWN covariates (Z_t
    # alignment) to undo the Z-selection that truncation induces, recovering
    # the true coefficient. Ignoring truncation must not.
    x, Z, t, (rate, coef) = _exp_ph_left_truncated_with_covariate()
    corrected = ExponentialPH.fit(x=x, Z=Z, t=t)
    naive = ExponentialPH.fit(x=x, Z=Z)

    assert np.allclose(corrected.params, [rate, coef], rtol=0.1)
    # Ignoring truncation biases the rate and the coefficient; the corrected
    # fit must be closer to the truth on the coefficient and pull the rate up.
    assert abs(naive.params[1] - coef) > abs(corrected.params[1] - coef)
    assert naive.params[0] < corrected.params[0]


def test_interval_censoring_matches_baseline():
    # The interval-censoring term must equal F(xr) - F(xl), matching the
    # base parametric fit when covariates are zero.
    rng = np.random.default_rng(1)
    x = 10.0 * rng.weibull(2.0, 400)
    xl = np.floor(x)
    xr = np.ceil(x + 1e-9)
    baseline = Weibull.fit(xl=xl, xr=xr)

    xc = [[a, b] for a, b in zip(xl, xr)]
    c = np.full(x.size, 2)
    Z = np.zeros((x.size, 1))
    model = WeibullPH.fit(x=xc, Z=Z, c=c)

    assert np.allclose(model.params[:2], baseline.params, atol=1e-2)


def test_accelerated_life_handles_truncation():
    # AcceleratedLife (parameter substitution) must accept truncated data and
    # produce a different fit than when truncation is ignored.
    rng = np.random.default_rng(2)
    tl = 2.0
    xs, Zs, ts = [], [], []
    for stress, alpha in [(1.0, 8.0), (2.0, 14.0)]:
        xi = alpha * rng.weibull(2.0, 500)
        xi = xi[xi > tl]
        xs.append(xi)
        Zs.append(np.full((xi.size, 1), stress))
        ts.append(
            np.column_stack([np.full(xi.size, tl), np.full(xi.size, np.inf)])
        )
    x = np.concatenate(xs)
    Z = np.concatenate(Zs)
    t = np.concatenate(ts)

    with_trunc = AcceleratedLife(Weibull, Power).fit(x=x, Z=Z, t=t)
    ignore_trunc = AcceleratedLife(Weibull, Power).fit(x=x, Z=Z)

    assert np.isfinite(with_trunc.neg_ll())
    assert not np.allclose(with_trunc.params, ignore_trunc.params, atol=1e-2)


def test_right_truncation_runs():
    # Right truncation (tr finite, tl = -inf) must be handled without error
    # and recover the baseline fit for zero covariates.
    rng = np.random.default_rng(3)
    tr = 18.0
    x = 10.0 * rng.weibull(2.0, 1000)
    x = x[x < tr]
    t = np.column_stack([np.full(x.size, -np.inf), np.full(x.size, tr)])
    Z = np.zeros((x.size, 1))

    baseline = Weibull.fit(x=x, tr=tr)
    model = WeibullPH.fit(x=x, Z=Z, t=t)

    assert np.allclose(model.params[:2], baseline.params, atol=1e-2)


def test_interval_truncation_matches_baseline():
    # Both truncation bounds finite (observation window (tl, tr)); must match
    # the truncated baseline for zero covariates.
    rng = np.random.default_rng(4)
    tl, tr = 2.0, 25.0
    x = 10.0 * rng.weibull(2.0, 2000)
    x = x[(x > tl) & (x < tr)]
    t = np.column_stack([np.full(x.size, tl), np.full(x.size, tr)])
    Z = np.zeros((x.size, 1))

    baseline = Weibull.fit(x=x, tl=tl, tr=tr)
    model = WeibullPH.fit(x=x, Z=Z, t=t)

    assert np.allclose(model.params[:2], baseline.params, atol=1e-2)


def test_partial_truncation_matches_baseline():
    # Only a subset of rows is truncated (the rest carry [-inf, inf]); the
    # correction must apply to the truncated subset alone.
    rng = np.random.default_rng(5)
    tl = 3.0
    x_trunc = 10.0 * rng.weibull(2.0, 1000)
    x_trunc = x_trunc[x_trunc > tl]
    x_full = 10.0 * rng.weibull(2.0, 500)

    x = np.concatenate([x_trunc, x_full])
    t = np.vstack(
        [
            np.column_stack(
                [np.full(x_trunc.size, tl), np.full(x_trunc.size, np.inf)]
            ),
            np.column_stack(
                [np.full(x_full.size, -np.inf), np.full(x_full.size, np.inf)]
            ),
        ]
    )
    Z = np.zeros((x.size, 1))

    tl_arr = np.concatenate(
        [np.full(x_trunc.size, tl), np.full(x_full.size, -np.inf)]
    )
    baseline = Weibull.fit(x=x, tl=tl_arr)
    model = WeibullPH.fit(x=x, Z=Z, t=t)

    assert np.allclose(model.params[:2], baseline.params, atol=1e-2)


def _delayed_entry_signed_data(seed=11, n=60):
    # Staggered delayed entry with *signed* covariates: the configuration
    # that corrupted the analytic Cox score/Hessian when the truncation
    # adjustment was forward-filled with ``minimum.accumulate`` (#250).
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, 2))
    x = rng.exponential(np.exp(-(0.5 * Z[:, 0] - 0.3 * Z[:, 1])))
    c = np.zeros(n, dtype=int)
    tl = np.where(rng.uniform(size=n) < 0.5, x * rng.uniform(0.1, 0.6, n), 0.0)
    return x, Z, c, tl


@pytest.mark.parametrize("method", ["efron", "breslow"])
def test_cox_delayed_entry_jacobian_matches_numeric(method):
    # Analytic score and observed information must match numerical
    # differentiation of the partial log-likelihood under delayed entry
    # with signed covariates (#250).
    from surpyval import CoxPH

    x, Z, c, tl = _delayed_entry_signed_data()
    factory = (
        CoxPH.create_efron_ll_jac_hess
        if method == "efron"
        else CoxPH.create_breslow_ll_jac_hess
    )
    ll, jac_hess = factory(x, Z, c, np.ones(len(x)), tl)[:2]

    beta = np.array([0.3, -0.2])
    eps = 1e-5
    eye = np.eye(2)
    num_jac = np.array(
        [
            (ll(beta + eps * eye[k]) - ll(beta - eps * eye[k])) / (2 * eps)
            for k in range(2)
        ]
    )
    ana_jac, ana_hess = jac_hess(beta)
    assert np.allclose(num_jac, np.asarray(ana_jac, float), atol=1e-5)

    num_hess = np.zeros((2, 2))
    for k in range(2):
        for m in range(2):
            ek, em = eps * eye[k], eps * eye[m]
            num_hess[k, m] = (
                ll(beta + ek + em)
                - ll(beta + ek - em)
                - ll(beta - ek + em)
                + ll(beta - ek - em)
            ) / (4 * eps * eps)
    assert np.allclose(num_hess, np.asarray(ana_hess, float), atol=1e-3)


def test_cox_tvc_fit_reaches_own_mle_with_signed_covariate():
    # Before #250 the corrupted score let ``root`` "converge" to a spurious
    # zero on start-stop data with a signed covariate. The fit must land on
    # the maximiser of the model's own partial likelihood.
    from scipy.optimize import minimize

    from surpyval import CoxPH

    rng = np.random.default_rng(42)
    n = 120
    rows_i, rows_xl, rows_xr, rows_c, rows_z = [], [], [], [], []
    for i in range(n):
        z1, z2 = rng.normal(), rng.normal()
        t = rng.exponential(np.exp(-0.4 * z2))
        change = 0.5 * t
        tend = min(t, 4.0)
        rows_i += [i, i]
        rows_xl += [0.0, change]
        rows_xr += [change, tend]
        rows_c += [1, 0 if t < 4 else 1]
        rows_z += [[z1], [z2]]
    i_arr = np.array(rows_i)
    xl = np.array(rows_xl)
    xr = np.array(rows_xr)
    c = np.array(rows_c)
    Z = np.array(rows_z)

    model = CoxPH.fit_tvc(i_arr, xl, xr, c, Z)
    beta_fit = np.atleast_1d(model.params)[0]

    ll = CoxPH.create_efron_ll_jac_hess(xr, Z, c, np.ones(len(xr)), xl)[0]
    direct = minimize(lambda b: ll(np.atleast_1d(b)), [0.0]).x[0]
    assert beta_fit == pytest.approx(direct, abs=1e-4)


# ---------------------------------------------------------------------------
# A truncated fit's inference is quiet.
# ---------------------------------------------------------------------------


def test_truncated_fit_inference_and_lognormal_path_are_quiet():
    x, Z = weibull_ph_data()
    n = 100
    i = np.r_[np.arange(n), np.arange(50)]
    xl = np.r_[np.zeros(n), x[:50]]
    xr = np.r_[x[:n], x[:50] + 5]
    c = np.r_[np.ones(50), np.zeros(50), np.zeros(50)]
    Zt = np.r_[np.zeros(n), np.ones(50)]
    model = WeibullPH.fit_tvc(i, xl, xr, c, Zt)
    lognormal = LogNormalPH.fit(x=x, Z=Z)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.standard_errors()
        model.cb([3.0], [0.0])
        model.param_cb("coef_0")
        lognormal.sf_tvc([1.0, 3.0], [[0.0], [1.0]], xl=[0.0, 2.0])


# ---------------------------------------------------------------------------
# #662: every fitter takes t, tl and tr (Design Principle 1)
# ---------------------------------------------------------------------------


def _stress_truncated():
    rng = np.random.default_rng(2)
    stress = np.repeat([1.0, 2.0, 4.0], 60)
    x = 20.0 * stress**-1.0 * rng.weibull(2.0, stress.size)
    keep = (x > 1.0) & (x < 30.0)
    return x[keep], stress[keep]


@pytest.mark.parametrize(
    "make",
    [
        lambda: AcceleratedLife(Weibull, Power),
        lambda: AFT(Weibull),
        lambda: WeibullPH,
        lambda: WeibullPO,
    ],
)
def test_662_parametric_fits_take_tl_and_tr(make):
    # AcceleratedLife and AFT refused tl / tr ("Did you mean 'x'?"); they
    # are the columns of t.
    x, stress = _stress_truncated()
    t = np.column_stack([np.ones(x.size), np.full(x.size, 30.0)])
    ref = make().fit(x, Z=stress, t=t)
    model = make().fit(x, Z=stress, tl=1.0, tr=np.full(x.size, 30.0))
    np.testing.assert_allclose(model.params, ref.params, rtol=1e-10)
    left = make().fit(x, Z=stress, tl=np.ones(x.size))
    t_left = np.column_stack([np.ones(x.size), np.full(x.size, np.inf)])
    np.testing.assert_allclose(
        left.params, make().fit(x, Z=stress, t=t_left).params, rtol=1e-10
    )
    with pytest.raises(ValueError, match="truncation once"):
        make().fit(x, Z=stress, t=t, tl=1.0)
    with pytest.raises(ValueError, match="tl has 2 values"):
        make().fit(x, Z=stress, tl=[1.0, 2.0])


# A likelihood with a higher peak than the fit's (``_second_peak.py``)

PEAKS_X = [2.559282, 2.516295, 2.652767, 2.652767, 2.416575, 2.652767]
PEAKS_X += [2.652767, 2.652767, 2.64159, 2.652767, 2.652767, 2.652767]
PEAKS_X += [2.652767, 2.529364, 2.476674, 2.562434, 2.652767, 2.563357]
PEAKS_X += [2.652767, 2.652767, 2.652767, 2.405493]
PEAKS_C = [0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0]
PEAKS_Z = [-0.3964508, -0.1219629, 0.1145695, -0.02000151, 0.2653029]
PEAKS_Z += [0.7950879, -0.1756102, -0.2471898, 0.7978938, -0.8781908]
PEAKS_Z += [1.99919, -0.737531, 1.389305, 0.749978, 1.176864, 0.1556108]
PEAKS_Z += [-0.7398635, 0.3152606, 0.9576715, -0.7616791, 1.011343]
PEAKS_Z += [0.3893465]


def _two_peaks(**options):
    Z = np.array(PEAKS_Z)[:, None]
    return LogNormalPO.fit(PEAKS_X, Z, c=PEAKS_C, tl=2.368952, **options)


def test_issue_2101_a_fit_below_a_higher_peak_says_so():
    with pytest.warns(UserWarning, match="A local maximum") as caught:
        model = _two_peaks()
    # The estimates are the lower peak's, as they were
    assert model.maximum == "local maximum"
    assert np.allclose(model.params, [0.985, 0.107, -0.417], atol=1e-3)
    assert "From another start" in repr(model).replace("local. ", "")
    # and the start it names leads to the higher one, which is silent
    text = str(caught[0].message)
    init = text.split("init=[")[1].split("]")[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        higher = _two_peaks(init=[float(v) for v in init.split(",")])
    assert higher.maximum == "not proven"
    assert np.isclose(model.neg_ll() - higher.neg_ll(), 1.6856, atol=1e-3)


def test_a_held_back_warning_costs_no_second_search(monkeypatch):
    def refuse(*args):
        raise AssertionError("searched again")

    monkeypatch.setattr(_fit_skeleton, "higher_peak", refuse)
    with quiet_maximum_warnings():
        assert _two_peaks().maximum == "not proven"


def test_data_without_truncation_are_not_searched_again(monkeypatch):
    def refuse(*args):
        raise AssertionError("searched again")

    monkeypatch.setattr(_fit_skeleton, "higher_peak", refuse)
    x, Z = weibull_ph_data(40, seed=1)[:2]
    assert WeibullPH.fit(x, Z).maximum == "verified"


def test_a_well_determined_truncated_fit_is_silent():
    x, Z, _, tl = _left_truncated_data(n=400)
    Z = np.random.default_rng(3).normal(size=(x.size, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert WeibullPH.fit(x, Z, tl=tl).maximum == "verified"


BOTH_X = [10.45, 6.24, 8.06, 6.43, 7.59, 10.46, 11.19, 11.74]
BOTH_X += [11.61, 9.44, 7.06, 7.81, 7.41, 9.28, 7.31, 5.18]
BOTH_Z = [-0.75, 1.33, -1.2, -0.51, -0.1, -0.85, 0.12, 0.67]
BOTH_Z += [-0.09, 0.17, -1.57, -0.77, -0.41, 1.34, -0.4, 1.59]


def test_a_window_lost_to_rounding_is_no_higher_peak():
    # Where the survival at both ends is tiny, their difference in ff is
    # floored, and the fit's likelihood read 1,555 for -279.29 (in exact
    # arithmetic, at 60 digits): that place was called a higher peak
    Z = np.array(BOTH_Z)[:, None]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = WeibullPH.fit(BOTH_X, Z, tl=5.0, tr=12.0)
    assert model.maximum == "not proven"
    there = in_logs(model.model, model.data, 25.0475, 2.81153, 6.1997)
    assert np.isclose(there, 279.288310, rtol=1e-8)


@pytest.mark.parametrize("fitter", [WeibullPH, LogNormalPO, AFT(Weibull)])
def test_the_likelihood_in_logs_is_the_fits_where_it_has_its_digits(fitter):
    x = [[4.0, 4.0], [5.0, 7.0], [6.0, 6.0], [3.0, 3.0], [8.0, 9.0]]
    x += [[5.0, 5.0], [7.0, 7.0], [4.5, 4.5]]
    c = [0, 2, 1, -1, 2, 0, 0, 0]
    t = [[1.0, 12.0], [2.0, np.inf], [1.0, 10.0], [1.0, 9.0]]
    t += [[-np.inf, 11.0], [-np.inf, np.inf], [2.0, np.inf], [1.0, 9.0]]
    Z = np.array([0.1, -0.5, 0.7, 0.2, -1.0, 0.4, 0.9, -0.3])[:, None]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fitter.fit(x, Z, c=c, t=t)
    params = (1.6, 0.6, 0.3) if fitter is LogNormalPO else (6.0, 2.0, 0.3)
    np.testing.assert_allclose(
        in_logs(fitter, model.data, *params),
        fitter.neg_ll(model.data, *params),
        rtol=1e-12,
    )


# Windows of which some open at 0, and a shape under 1 (#2391)
OPEN_X = [0.709, 1.947, 10.027, 1.399, 18.242, 0.584]
OPEN_X += [7.079, 0.316, 9.138, 3.179, 2.684, 7.263]
OPEN_Z = np.array([2.0, 2, 0, 2, 1, 2, 2, 2, 2, 0, 2, 1])[:, None]
OPEN_TL = [0, 0, 0.163, 0, 1.605, 0, 0.468, 0, 4.997, 0, 0, 0]
OPEN_TR = [8.885, np.inf, np.inf, np.inf, np.inf, 14.645]
OPEN_TR += [7.531, np.inf, np.inf, 11.722, np.inf, 19.124]


def test_issue_2391_the_best_fit_is_not_called_a_lower_peak():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = WeibullPH.fit(OPEN_X, OPEN_Z, tl=OPEN_TL, tr=OPEN_TR)
    assert model.maximum == "not proven"
    assert np.isclose(model.neg_ll(), 27.625417, atol=1e-6)
    assert np.allclose(model.params, [22.693, 0.9986, 1.0772], atol=1e-3)


@pytest.mark.parametrize("fitter", [WeibullPH, WeibullPO, AFT(Weibull)])
@pytest.mark.parametrize("tl, tr", [(OPEN_TL, OPEN_TR), (0.0, np.inf)])
def test_the_likelihood_in_logs_has_a_slope_where_a_window_opens_at_0(
    fitter, tl, tr
):
    with quiet_maximum_warnings():
        data = fitter.fit(OPEN_X, OPEN_Z, tl=tl, tr=tr).data
    at = np.array([20.0, 0.8, 0.5])
    slope = grad(lambda p: in_logs(fitter, data, *p))(at)
    np.testing.assert_allclose(
        slope, grad(lambda p: fitter.neg_ll(data, *p))(at), rtol=1e-9
    )


def test_no_higher_peak_is_named_where_the_slope_at_the_fit_is_lost():
    # (a slope of 0 * inf at the fit itself, and a number everywhere else)
    def fun(u):
        return anp.sum((u - 1.0) ** 2) + 0.0 * anp.sqrt(anp.sum(u**2))

    with np.errstate(all="ignore"):
        assert np.isfinite(fun(np.zeros(2)))
        assert not np.any(np.isfinite(grad(fun)(np.zeros(2))))
    assert higher_peak(fun, np.zeros(2), np.eye(2), {1: 1.0}, (0,)) is None


def test_the_search_for_a_higher_peak_says_nothing_of_its_steps():
    # (its line search took steps so long that their sums overflowed: 322
    # warnings of numpy's from a fit that is right)
    x = [3, 8, 7, 10, [8, 9], 6, 6]
    Z = np.array([0.0, 0, 1, 0, 1, 1, 0])[:, None]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = WeibullPH.fit(
            x, Z, c=[0, 1, 1, 1, 2, 0, 1], tl=[0, 1, 1, 3, 2, 5, 2]
        )
    assert model.maximum == "not proven"
    assert np.isclose(model.neg_ll(), 9.463276, atol=1e-6)


def test_refits_whose_estimates_alone_are_used_are_not_searched_again(
    monkeypatch,
):
    from surpyval import ParametricCompetingRisksRegression

    Z = np.array(PEAKS_Z)[:, None]
    model = LogNormalPH.fit(PEAKS_X, Z, c=PEAKS_C, tl=2.368952)
    causes = [None if c else 1 + k % 2 for k, c in enumerate(PEAKS_C)]
    risks = ParametricCompetingRisksRegression.fit(
        PEAKS_X, Z, causes, tl=2.368952
    )

    # (counted: a refit that raises is only a failed one)
    searched = []
    monkeypatch.setattr(
        _fit_skeleton, "higher_peak", lambda *args: searched.append(args)
    )
    model.maximum = "local maximum"
    # it is diagnosed as a verified fit is
    assert model.diagnose() is not None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        risks.cb(2.5, [0.0], 1, method="bootstrap", n_boot=3, random_state=1)
    assert searched == []


# Likelihood-ratio bounds whose region goes on past the first extreme that a
# search from the estimate finds (``univariate/_lr_outline.py``). The right
# values are from likelihoods written separately.


def _silent_cb(model, x):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return model.cb([x], Z=[[1.0]], alpha_ci=0.01, method="lr").ravel()


def test_issue_2076_weibull_ph_99_percent_lower_bound_on_sf():
    x = [1.284, 1.365, 1.193, 1.717, 1.843, 1.072, 1.023, 1.213, 1.082]
    x += [1.637, 1.612]
    tl = [0.92, 0.992, 0.362, 0.832, 0.997, 0.738, 1.015, 0.685, 0.925]
    tl += [0.846, 0.911]
    Z = [2.23, 0.72, -0.43, -0.44, 2.46, -0.6, 0.19, -0.28, -0.5, -2.39]
    Z += [-1.27]
    model = WeibullPH.fit(x, np.array(Z)[:, None], tl=tl)
    lower, upper = _silent_cb(model, 1.365)  # (0.05097, with a warning)
    assert np.isclose(lower, 0.04147, rtol=2e-4)
    assert np.isclose(upper, 0.82206, rtol=2e-4)


def test_issue_2076_weibull_aft_99_percent_lower_bound_on_sf():
    x = [1.4615, 0.707, 0.6472, 0.7589, 1.3994, 0.7223, 1.4615, 1.1566]
    x += [1.4615, 0.7889, 0.6468, 1.4615, 1.4593, 1.4615, 1.4615, 1.4615]
    x += [1.4615, 1.4615, 1.4615, 1.2145, 1.3714, 1.4615, 1.4615, 0.5375]
    c = [1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 0, 0]
    c += [1, 1, 0]
    tl = [0.4004, 0.0679, 0.2941, 0.1741, 0.5979, 0.5121, 1.1581, 1.0485]
    tl += [0.5284, 0.3669, 0.2314, 1.1176, 0.2656, 0.425, 0.6151, 0.9737]
    tl += [1.0496, 1.2489, 0.6923, 0.3147, 0.4356, 0.3807, 0.9103, 0.0193]
    Z = [0.8581, 0.8586, 0.5225, 2.2404, -1.5502, -0.0178, -0.5487]
    Z += [-0.024, 0.2821, 1.1555, 1.3643, -0.3789, 0.1278, -0.3548]
    Z += [0.7565, -1.3374, -0.1659, -0.3902, -0.3903, 1.4935, 1.3252]
    Z += [0.3219, -0.9024, 0.599]
    model = WeibullAFT.fit(x, np.array(Z)[:, None], c=c, tl=tl)
    lower, upper = _silent_cb(model, 1.1566)  # (0.12892, with a warning)
    assert np.isclose(lower, 0.12630, rtol=2e-4)


def test_issue_2100_a_coefficient_with_no_end_on_either_side():
    # (-229 and 76, where the scale ran out of doubles)
    x = [50.26095, 48.70505, 54.18134, 106.4115, 89.02082, 75.0332]
    x += [54.28378, 82.03465, 124.7557, 54.82836, 49.10915, 49.94795]
    x += [47.68057, 67.94773, 56.30349]
    Z = [[v] for v in (1, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0)]
    model = WeibullAFT.fit(x, Z, tl=46.22649)
    bound = model.param_cb("coef_0", alpha_ci=0.01, method="lr")
    assert np.array_equal(np.ravel(bound), [-np.inf, np.inf])


#: Issue #2400: failures that are in the data only because they came by ``tr``,
#: so late in that time that ever rarer failures fit ever better
_RARE = [
    ([2.4, 9.8, 8.3, 4.2, 3.8, 2.0, 2.9], [3, 10, 9, 5, 4, 3, 6])
    + ([0, 1, 1, 1, 0, 0, 1], [1, 3, 1, 1, 1, 3, 3]),
    ([9.7, 9.0, 4.8, 9.7, 11.0, 7.1, 2.9], [10, 10, 6, 10, 11, 8, 4])
    + ([0, 1, 0, 1, 1, 0, 0], [1, 1, 3, 1, 1, 3, 3]),
    ([10.7, 4.8, 5.0, 2.4, 1.3, 4.9], [11, 6, 9, 4, 3, 5])
    + ([0, 1, 0, 0, 1, 1], [1] * 6),
    ([1.8, 8.3, 9.0, 3.4], [3, 9, 10, 4], [0, 1, 0, 0], [1, 3, 1, 3]),
    ([6.9, 2.3, 1.2, 2.7, 8.5, 10.6, 1.9], [10, 4, 9, 5, 10, 11, 10])
    + ([0, 1, 0, 1, 1, 0, 0], [3, 1, 1, 1, 1, 3, 1]),
    ([4.1, 9.5, 2.6, 10.4, 2.1], [5, 10, 3, 11, 3])
    + ([0, 1, 1, 0, 0], [1, 1, 1, 1, 3]),
]


@pytest.mark.parametrize("rows", _RARE)
@pytest.mark.parametrize(
    "fitter",
    [
        surv.WeibullPH,
        surv.WeibullAFT,
        surv.AFT(surv.LogLogistic),
        surv.PO(surv.LogLogistic),
    ],
    ids=["WeibullPH", "WeibullAFT", "LogLogisticAFT", "LogLogisticPO"],
)
def test_issue_2400_a_scale_that_runs_off_is_told_of(fitter, rows):
    x, tr, Z, n = rows
    with pytest.warns(UserWarning, match="No finite maximum") as said:
        model = fitter.fit(x, Z=Z, tr=tr, n=n)
    assert len(said) == 1
    text = str(said[0].message)
    assert "alpha" in text
    if "ran off" in text:
        # (it is not said that there is no best answer)
        assert "whether other parameters are better is not known" in text
        assert "keeps increasing" not in text
    assert model.maximum == "no finite maximum"


def test_issue_2400_a_best_answer_is_not_warned_of():
    # the same ages, with some units watched whether they failed or not
    x, tr, Z, n = _RARE[2]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for fitter in (surv.WeibullPH, surv.WeibullAFT):
            model = fitter.fit(
                [*x, 3, 6, 8, 4, 7, 5],
                Z=[*Z, 0, 0, 0, 1, 1, 1],
                tr=[*tr, *[np.inf] * 6],
            )
            assert model.maximum == "not proven"


def test_issue_2400_better_parameters_elsewhere():
    # A search that stopped level with the limit, on data that the baseline
    # alone has a best answer for, and one better than the limit
    data = surv.SurpyvalData(x=[9.5, 5], n=[20, 1], tr=[10, 10])
    limit = _fit_skeleton.best_limit(surv.Weibull, data)
    alone = surv.Weibull.fit(x=[9.5, 5], n=[20, 1], tr=10)
    assert -alone.neg_ll() > limit.log_likelihood + 0.1
    level = SimpleNamespace(fun=-limit.log_likelihood)
    verdict = _fit_skeleton.SearchVerdict(level, "not proven", None, [])
    held = _fit_skeleton.held_to_a_limit(verdict, data, surv.WeibullPH, {})
    assert held.maximum == "unverified"
    assert "other parameters are better" in held.reason
    # One that is above the limit is left as it is
    above = verdict._replace(res=SimpleNamespace(fun=level.fun - 0.01))
    asked = (above, data, surv.WeibullPH, {})
    assert _fit_skeleton.held_to_a_limit(*asked) is above


def _level_verdict(below):
    """A search that passed the checks ``below`` the limit of ``_RARE[2]``."""
    x, tr = _RARE[2][:2]
    data = surv.SurpyvalData(x=x, tr=tr)
    limit = _fit_skeleton.best_limit(surv.Weibull, data)
    res = SimpleNamespace(fun=below - limit.log_likelihood)
    return data, _fit_skeleton.SearchVerdict(res, "not proven", None, [])


@pytest.mark.parametrize(
    "fixed, bounds, said",
    [
        ({}, [(None, None)], True),
        ({"coef_0": 0.0}, [(None, None)], True),
        ({}, [(0, None)], True),
        ({"beta": 2.0}, [(None, None)], False),
        ({"coef_0": 0.5}, [(None, None)], False),
        ({}, [(0.1, None)], False),
        ({}, [(None, -0.1)], False),
    ],
)
def test_issue_2400_nothing_where_the_limit_is_out_of_reach(
    fixed, bounds, said
):
    data, verdict = _level_verdict(1e-9)
    asked = (verdict, data, surv.WeibullPH, fixed, bounds)
    held = _fit_skeleton.held_to_a_limit(*asked)
    assert (held.maximum == "no finite maximum") == said
    assert said or held is verdict


def test_issue_2400_a_peak_below_the_limit_did_not_run_off():
    data, verdict = _level_verdict(0.5)
    asked = (verdict, data, surv.WeibullPH, {})
    held = _fit_skeleton.held_to_a_limit(*asked)
    assert held.maximum == "local maximum" and not held.runaway
    with pytest.warns(UserWarning, match="A local maximum: a law") as said:
        _fit_skeleton.say_verdict(held)
    text = str(said[0].message)
    assert "0.5 higher" in text and "runs on" not in text


#: An ExponentialPH with two peaks, 32 apart, on data that have a best answer
_TWO_PEAKS = {
    "x": [1.132, 13.778, 0.01, 10.61, 0.54, 0.005],
    "tr": [4.231, np.inf, 0.734, 14.599, np.inf, 0.146],
    "Z": [2, 1, 3, 0, 0, -1],
    "n": [20, 2, 2, 2, 2, 20],
}


@pytest.mark.parametrize("center", [False, True])
def test_a_fit_goes_up_where_a_best_answer_is_proven_to_exist(center):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = surv.ExponentialPH.fit(**_TWO_PEAKS, center=center)
    assert model.maximum == "not proven" and model.maximum_exists is True
    assert -model.neg_ll() == pytest.approx(31.03336, abs=1e-4)
    # (the peak that it left)
    (lower,) = model.other_peaks
    assert lower.below == pytest.approx(32.13198, abs=1e-4)
    there = model.model.neg_ll(model.data, *lower.params)
    if not center:
        assert there == pytest.approx(model.neg_ll() + lower.below, abs=1e-6)


def test_a_fit_stays_where_that_is_not_known(monkeypatch):
    # (the higher peak may describe the data in their windows alone, #2101)
    monkeypatch.setattr(_fit_skeleton, "shown_to_exist", lambda *args: False)
    monkeypatch.setattr(_along_a_coefficient, "has_a_best", lambda held: False)
    with pytest.warns(UserWarning, match="from another start it is higher"):
        model = surv.ExponentialPH.fit(**_TWO_PEAKS)
    assert model.maximum == "local maximum"
    # (the peak that it did not go to is told of)
    (higher,) = model.other_peaks
    assert higher.below == pytest.approx(-32.13198, abs=1e-4)


def test_a_fit_below_a_limit_is_told_of_a_higher_peak_too(monkeypatch):
    # The hint where to fit again was lost where a law that the baseline tends
    # to is above the fit
    def below(verdict, *args):
        reason = _fit_skeleton._BELOW_A_LAW.format("Exponential", 1.0)
        return verdict._replace(maximum="local maximum", reason=reason)

    monkeypatch.setattr(_fit_skeleton, "shown_to_exist", lambda *args: False)
    monkeypatch.setattr(_along_a_coefficient, "has_a_best", lambda held: False)
    monkeypatch.setattr(_fit_skeleton, "held_to_a_limit", below)
    with pytest.warns(UserWarning, match="A local maximum") as said:
        model = surv.ExponentialPH.fit(**_TWO_PEAKS)
    assert len(said) == 1 and "init=[" in str(said[0].message)
    assert model.maximum == "local maximum"
    # with nothing higher found, the law is told of
    monkeypatch.setattr(_fit_skeleton, "_look_for_higher", lambda *args: None)
    monkeypatch.setattr(_every_peak, "peaks_along", lambda *args: None)
    with pytest.warns(UserWarning, match="only tends to") as said:
        surv.ExponentialPH.fit(**_TWO_PEAKS)
    assert len(said) == 1


@pytest.mark.parametrize(
    "fitter", [surv.PO(surv.Weibull), surv.PH(surv.LogLogistic)]
)
def test_what_only_the_search_saw_is_said_of_the_search(fitter):
    # (nothing proves that these have no best answer)
    x, tr, Z, n = _RARE[2]
    with pytest.warns(UserWarning, match="the search ran off with") as said:
        model = fitter.fit(x, Z=Z, tr=tr, n=n)
    assert len(said) == 1 and model.maximum == "no finite maximum"
    text = str(said[0].message)
    assert f"alpha ({model.params[0]:.4g})" in text
    assert "whether other parameters are better is not known" in text


def test_a_late_entry_far_out_does_not_hide_the_best_answer():
    """The rows beside a late entry far out keep their digits: the search
    ended at a likelihood 5.9 too high, "unverified". The best is by hand, in
    40 digits."""
    inf = np.inf
    model = surv.WeibullAFT.fit(
        [1.3, 7.0, 1.9, 8.4, 4.3],
        Z=[0, 1, 1, 0, 2],
        c=[0, 0, 1, -1, 0],
        n=[3, 2, 3, 2, 2],
        tl=[0, 0, 0, 6.9, 0],
        tr=[2, inf, inf, 9, 5],
    )
    assert model.maximum == "not proven"
    assert -model.neg_ll() == pytest.approx(2.41474096620826, abs=1e-7)


#: Samples on which the scale runs off at some covariates and not at others:
#: found by a search of random ones, each fit below the law it can tend to
_AT_SOME = [
    (
        surv.WeibullAFT,
        {
            "x": [4.3, 9.1, 2.2, 3.8, 4.7, 3.3, 7.7],
            "tr": [7, 10, 3, 5, 6, 9, 9],
            "Z": [3, 2, 2, 0, 1, 1, 1],
            "n": [1, 3, 1, 1, 3, 1, 1],
        },
        -14.872144504463613,
    ),
    (
        surv.AFT(surv.LogLogistic),
        {
            "x": [6.7, 6.3, 6.8, 10.6, 6.1, 5.9],
            "tr": [8, 7, 11, 11, 9, 9],
            "Z": [1, 1, 3, 2, 3, 2],
            "n": [1, 1, 1, 1, 3, 1],
        },
        -9.895581676203536,
    ),
    (
        surv.AFT(surv.LogLogistic),
        {
            "x": [2.7, 6.1, 4.5, 5.0, 5.4, 1.5, 6.1],
            "tr": [3, 8, np.inf, 5, np.inf, np.inf, np.inf],
            "Z": [2, 3, 0, 1, 0, 0, 0],
            "n": [1, 3, 1, 3, 1, 1, 1],
        },
        -13.924304306310757,
    ),
    # (the shape held at 1: those at 2 keep a rate, 104 above the fit)
    (
        surv.ExponentialPH,
        {
            "x": [0.573, 0.414, 0.022, 0.24, 0.007, 0.055, 16.904, 0.006],
            "tr": [0.766, 0.529, 0.143, 2.888, 3.95, 1.466, 16.971, 3.013],
            "Z": [-1, 1, 2, -2, 2, 2, 1, -1],
            "n": [2, 2, 2, 2, 20, 20, 20, 20],
        },
        25.498437403263523,
    ),
]


@pytest.mark.parametrize("fitter, data, limit", _AT_SOME)
def test_issue_2400_a_law_of_some_groups_is_above(fitter, data, limit):
    with pytest.warns(UserWarning, match="A local maximum: a law") as said:
        model = fitter.fit(**data)
    assert model.maximum == "local maximum"
    assert "at some covariates and not at others" in str(said[0].message)
    # (the limit is that of the page's formulas, worked out on their own)
    assert -model.neg_ll() < limit
    below = re.search(r"is ([\d.]+) higher", str(said[0].message))
    assert float(below[1]) == pytest.approx(limit + model.neg_ll(), rel=0.01)


def _covariate_data(Z, **data):
    data = surv.SurpyvalData(**data)
    data.add_covariates(np.asarray(Z, dtype=float).reshape(len(data.x), -1))
    return data


@pytest.mark.parametrize(
    "kind, dist, params, far",
    [
        # In each the units at 0 failed before 10 and are seen only so; those
        # at 1 have one failure that is seen whatever its age. ``far`` are the
        # parameters with the rate at 0 made ``e ** -t`` of itself
        (
            "Proportional Hazard",
            surv.Weibull,
            lambda a, b, c: [a, b, c],
            lambda a, b, c, t: [a * np.exp(t / b), b, c + t],
        ),
        (
            "Accelerated Failure Time",
            surv.Weibull,
            lambda a, b, c: [a, b, c],
            lambda a, b, c, t: [a * np.exp(t / b), b, c + t / b],
        ),
        (
            "Proportional Odds",
            surv.LogLogistic,
            lambda a, b, c: [a, b, c],
            lambda a, b, c, t: [a * np.exp(t / b), b, c - t],
        ),
    ],
    ids=["PH", "AFT", "PO"],
)
def test_the_law_of_some_groups_is_what_the_likelihood_tends_to(
    kind, dist, params, far
):
    data = _covariate_data(
        [0, 0, 0, 1, 1, 1],
        x=[9.0, 9.5, 8.0, 4.0, 7.0, 5.0],
        tr=[10, 10, 10, np.inf, 9, 8],
    )
    family = {
        "Proportional Hazard": surv.PH,
        "Accelerated Failure Time": surv.AFT,
        "Proportional Odds": surv.PO,
    }[kind](dist)
    law = _rare_groups.rare_groups(kind, dist, data, params(8.0, 3.0, 0.1))
    assert law.coefficients == (0,) and law.baseline == (0,)

    # The best of the likelihood with those at 0 so rare
    def neg_ll(u):
        at = far(np.exp(u[0]), np.exp(u[1]), u[2], 18.0)
        with np.errstate(all="ignore"):
            value = float(in_logs(family, data, *at))
        return value if np.isfinite(value) else 1e9

    best = minimize(
        neg_ll,
        [np.log(8.0), np.log(3.0), 0.0],
        method="Nelder-Mead",
        options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 4000},
    )
    assert law.limit.log_likelihood == pytest.approx(-best.fun, abs=1e-6)


def test_no_law_of_groups_where_each_has_a_failure_seen_at_any_age():
    data = _covariate_data(
        [0, 0, 1, 1], x=[3.0, 5.0, 4.0, 6.0], tr=[4, np.inf, 5, np.inf]
    )
    asked = ("Proportional Hazard", surv.Weibull, data, [5.0, 2.0, 0.0])
    assert _rare_groups.rare_groups(*asked) is None


@pytest.mark.parametrize(
    "family, dist, start, far",
    [
        (surv.PH, surv.Gompertz, 0.3, lambda s: [s, 1e-9]),
        (surv.PO, surv.Gompertz, 0.3, lambda s: [s, 1e-9]),
        (surv.AFT, surv.Gompertz, 0.3, lambda s: [s, 1e-9]),
        (surv.AFT, surv.Gamma, 0.7, lambda s: [np.exp(s), 1e-9]),
        (surv.AFT, surv.Gumbel, 0.7, lambda s: [25 * np.exp(s), np.exp(s)]),
    ],
    ids=[
        "PH-Gompertz",
        "PO-Gompertz",
        "AFT-Gompertz",
        "AFT-Gamma",
        "AFT-Gumbel",
    ],
)
def test_the_law_of_ever_rarer_failures(family, dist, start, far):
    x, tr, Z, _ = _RARE[2]
    data = _covariate_data(Z, x=x, tr=tr)
    fitter = family(dist)
    params = {
        "Gompertz": [0.3, 1.0],
        "Gamma": [2.0, 1.0],
        "Gumbel": [5.0, 2.0],
    }[dist.name]
    law = _rare_groups.all_rare(
        fitter._penalised_kind, dist, data, [*params, 0.0]
    )

    def neg_ll(u):
        with np.errstate(all="ignore"):
            value = float(in_logs(fitter, data, *far(u[0]), u[1]))
        return value if np.isfinite(value) else 1e9

    best = minimize(
        neg_ll,
        [start, 0.0],
        method="Nelder-Mead",
        options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 4000},
    )
    assert law.limit.log_likelihood == pytest.approx(-best.fun, abs=1e-5)


def test_issue_2400_an_additive_hazards_scale_that_runs_off_is_told_of():
    x, tr, Z, n = _RARE[0]
    with pytest.warns(UserWarning, match="No finite maximum") as said:
        model = surv.WeibullAH.fit(x, Z=Z, tr=tr, n=n)
    assert model.maximum == "no finite maximum"
    assert "the Weibull baseline's alpha" in str(said[0].message)


def test_issue_2400_only_what_runs_off_is_named():
    # Every row's failures become rare at once: the coefficient stays
    x, tr, Z = [8.9, 9.8, 7.7, 9.9], [9, 10, 8, 10], [0, 1, 0, 1]
    data = _covariate_data(Z, x=x, tr=tr)
    asked = ("Proportional Hazard", surv.Exponential, data, [1e-9, 0.4])
    law = _rare_groups.as_failures_become_rare(*asked)
    assert law.coefficients == () and law.baseline == (0,)
    # (each age is then as likely as another in its window)
    assert law.limit.log_likelihood == pytest.approx(-np.sum(np.log(tr)))


#: Samples on which a search stopped on level ground, with one group's failures
#: rare, and said that there is no best answer. There is one: each of these is
#: proven the highest by ``maximum_check``'s cells, over every parameter value
_PAST_LEVEL_GROUND = [
    (
        surv.PO(surv.LogLogistic),
        [5.0, 2.7, 8.1, 2.6],
        [6, np.inf, 9, 3],
        [[1, 0], [0, 0], [0, 1], [0, 1]],
        [1, 1, 1, 1],
        -0.4212540218569,
    ),
    (
        surv.PO(surv.LogLogistic),
        [5.2, 6.7, 2.9, 3.6],
        [6, 10, 3, 5],
        [[1, 0], [1, 0], [0, 0], [0, 1]],
        [1, 1, 1, 1],
        -0.1120771498615,
    ),
    (
        surv.PO(surv.LogLogistic),
        [2.9, 6.7, 2.7, 6.1],
        [3, 10, 3, 7],
        [0, 0, 1, 0],
        [1, 1, 3, 1],
        4.8394043598356,
    ),
    (
        surv.WeibullPH,
        [9.6, 3.9, 4.8, 8.8, 4.3],
        [10, 4, 5, 9, 9],
        [2, 0, 0, 3, 1],
        [1, 3, 1, 1, 1],
        -2.4513781484620,
    ),
    (
        surv.PO(surv.LogLogistic),
        [2.9, 5.4, 7.8, 10.2],
        [np.inf, 6, 8, 11],
        [0, 1, 1, 1],
        [1, 1, 1, 1],
        -0.1013098808585,
    ),
    (
        # (this one stopped at a peak below a limit)
        surv.AFT(surv.LogLogistic),
        [1.7, 7.5, 5.0, 4.7, 4.7, 4.1],
        [np.inf, 9, 5, 7, 7, np.inf],
        [0, 1, 2, 3, 3, 0],
        [1, 1, 3, 3, 1, 3],
        -15.5676049460769,
    ),
    (
        # (and this one level with a limit, 10 below)
        surv.PO(surv.LogLogistic),
        [6.8, 9.0, 9.8, 7.4, 1.7, 7.3, 8.5, 1.0],
        [7, 10, 10, 8, 2, 8, 9, 2],
        [-1.1, 2.4, -0.5, -1.1, -0.8, -0.6, -0.3, -2.3],
        [2, 3, 1, 2, 2, 1, 3, 2],
        -2.4716875679525,
    ),
]


@pytest.mark.parametrize("fitter, x, tr, Z, n, best", _PAST_LEVEL_GROUND)
def test_issue_2400_a_search_goes_back_from_level_ground(
    fitter, x, tr, Z, n, best
):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # (the peak that one of them leaves is only 0.89 lower)
        warnings.filterwarnings("ignore", "The data fit two sets of")
        model = fitter.fit(x, Z=Z, tr=tr, n=n)
    assert model.maximum == "not proven"
    assert -model.neg_ll() == pytest.approx(best, abs=1e-6)


_KINDS = {
    surv.PH: "Proportional Hazard",
    surv.PO: "Proportional Odds",
    surv.AFT: "Accelerated Failure Time",
}


def _frame(family, dist, Z, **data):
    return _rare_groups._frame(
        _KINDS[family], dist, _covariate_data(Z, **data)
    )


@pytest.mark.parametrize(
    "family, dist, params",
    [
        (surv.PH, surv.Weibull, [4.0, 2.5, 0.7]),
        (surv.PH, surv.Exponential, [0.2, 0.7]),
        (surv.PH, surv.Gumbel, [4.0, 1.5, 0.7]),
        (surv.AFT, surv.Weibull, [4.0, 2.5, 0.7]),
        (surv.AFT, surv.LogLogistic, [4.0, 2.5, 0.7]),
        (surv.PO, surv.LogLogistic, [4.0, 2.5, 0.7]),
        (surv.PO, surv.Logistic, [4.0, 1.5, 0.7]),
    ],
)
def test_the_likelihood_with_care_is_the_likelihood(family, dist, params):
    # every kind of row and of window, near the data, and the way back to the
    # parameters
    rows = {
        "x": [[3, 3], [5, 5], [4, 4], [2, 6], [7, 7], [3, 3]],
        "c": [0, 1, -1, 2, 0, 0],
        "tl": [0, 0, 1, 0, 2, 1],
        "tr": [6, np.inf, 5, np.inf, np.inf, 9],
        "n": [1, 2, 1, 3, 1, 2],
    }
    data = _covariate_data([0, 1, 2, 1, 0, 2], **rows)
    fitter = family(dist)
    careful = _rare_groups.log_likelihood_with_care(
        _KINDS[family], dist, data, params
    )
    assert careful == pytest.approx(-float(in_logs(fitter, data, *params)))
    frame = _rare_groups._frame(_KINDS[family], dist, data)
    assert frame.params(frame.point(params)) == pytest.approx(params)


def test_only_what_became_rare_is_brought_back():
    data = {"x": [3.0, 5.0, 4.0], "tr": [4, 6, 5]}
    frame = _frame(surv.PH, surv.Weibull, [0, 1, 1], **data)
    near = frame.point([4.0, 2.0, 0.1])
    assert _rare_groups._back_among_the_data(frame, near) is None
    # with a coefficient far down those at 1 are rare: they alone come back
    far = frame.point([4.0, 2.0, -20.0])
    back = frame.params(_rare_groups._back_among_the_data(frame, far))
    assert back[:2] == pytest.approx([4.0, 2.0])
    assert -2.0 < back[2] < 2.0


def test_what_failed_before_the_data_is_brought_back_too():
    # (the logistic law can have all its failures before a late unit came; for
    # a Weibull the hazard is then without limit)
    data = {"x": [3.0, 5.0, 4.0], "tl": [2, 4, 3]}
    frame = _frame(surv.PO, surv.LogLogistic, [0, 1, 1], **data)
    far = frame.point([4.0, 2.0, -20.0])
    back = frame.params(_rare_groups._back_among_the_data(frame, far))
    assert back[:2] == pytest.approx([4.0, 2.0])
    assert -2.0 < back[2] < 2.0
    frame = _frame(surv.PH, surv.Weibull, [0, 1, 1], **data)
    far = frame.point([4.0, 2.0, 20.0])
    assert _rare_groups._back_among_the_data(frame, far) is None


@pytest.mark.parametrize("unit", [24.0, 1.0 / 24.0, 1e-3])
@pytest.mark.parametrize("k", [3, 5])
def test_issue_2400_the_same_answer_in_hours_and_in_days(k, unit):
    fitter, x, tr, Z, n, best = _PAST_LEVEL_GROUND[k]
    with warnings.catch_warnings():
        warnings.filterwarnings("error")
        warnings.filterwarnings("ignore", "The data fit two sets of")
        model = fitter.fit(
            np.multiply(x, unit), Z=Z, tr=np.multiply(tr, unit), n=n
        )
    assert model.maximum == "not proven"
    found = -model.neg_ll() + np.sum(n) * np.log(unit)
    assert found == pytest.approx(best, abs=1e-6)


def test_issue_2400_a_climb_that_runs_off_is_no_answer():
    # From this fit, at a peak below a limit, a climb goes on towards a limit
    # that is higher still: to judge its end took a minute
    data = _covariate_data(
        [-1.4, -1.9, 0.5, 0.4, -1.4, -0.8, -0.7, 0.4],
        x=[3.7, 2.4, 4.0, 8.0, 7.1, 4.4, 7.5, 5.9],
        c=[0, 0, 0, 0, -1, 0, 0, 0],
        n=[2, 2, 1, 2, 1, 3, 1, 3],
        tl=[0, 0.1, 1.2, 5.1, 5.3, 0, 0, 0],
        tr=[6, 3, np.inf, 8, 8, 5, 8, 6],
    )
    with pytest.warns(UserWarning, match="A local maximum"):
        model = surv.WeibullPH.fit(
            data.x, data.Z, data.c, data.n, tl=data.tl, tr=data.tr
        )
    asked = (_KINDS[surv.PH], surv.Weibull, data, model.params)
    limit = _rare_groups.rare_groups(*asked).limit.log_likelihood
    assert limit > -model.neg_ll()
    found = _rare_groups.better_answer(*asked)
    assert found is None or found.log_likelihood <= -model.neg_ll() + 1e-6


def test_issue_2400_nothing_is_searched_again_where_something_is_held(
    monkeypatch,
):
    asked = []
    monkeypatch.setattr(
        _fit_skeleton, "better_answer", lambda *args: asked.append(args)
    )
    fitter, x, tr, Z, n, _ = _PAST_LEVEL_GROUND[3]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitter.fit(x, Z=Z, tr=tr, n=n)
        assert len(asked) == 1
        fitter.fit(x, Z=Z, tr=tr, n=n, fixed={"beta": 7.6})
        fitter.fit(x, Z=Z, tr=tr, n=n, fixed={"coef_0": -0.9})
    assert len(asked) == 1


def test_issue_2400_a_peak_left_for_a_higher_one_is_kept():
    # (the AFT(LogLogistic) above: its search stopped at a peak at -16.457)
    fitter, x, tr, Z, n, best = _PAST_LEVEL_GROUND[5]
    with pytest.warns(UserWarning, match="fit two sets of LogLogistic"):
        model = fitter.fit(x, Z=Z, tr=tr, n=n)
    (lower,) = model.other_peaks
    assert best - lower.below == pytest.approx(-16.456932, abs=1e-5)


def _verdict(fun, maximum):
    level = SimpleNamespace(fun=fun)
    return _fit_skeleton.SearchVerdict(level, maximum, None, [])


@pytest.mark.parametrize(
    "came_from, found, judged, moves",
    [
        ("no finite maximum", 4.0, "not proven", True),
        ("local maximum", 4.0, "not proven", True),
        # another way off, or a peak below a limit, is no answer
        ("no finite maximum", 4.0, "no finite maximum", False),
        ("local maximum", 4.0, "local maximum", False),
        # no higher, or only by creeping on: it is not even judged
        ("no finite maximum", 5.0, None, False),
        ("no finite maximum", 5.0 - 5e-5, None, False),
    ],
)
def test_issue_2400_a_fit_moves_only_to_an_answer(
    came_from, found, judged, moves
):
    def whole(params):
        assert judged is not None
        return _verdict(found, judged)

    first = _verdict(5.0, came_from)
    verdict = _fit_skeleton._back_from_a_limit(
        first,
        lambda: _rare_groups.Better(np.zeros(1), -found, -5.0),
        whole,
        lambda one: -one.res.fun,
    )
    assert (verdict.res.fun == found) if moves else (verdict is first)


def test_issue_2400_a_fit_that_passed_is_not_searched_again():
    first = _verdict(5.0, "not proven")
    kept = _fit_skeleton._back_from_a_limit(first, None, None, None)
    assert kept is first


@pytest.mark.parametrize("before, after", [(-6.0, -4.0), (-5.0, -4.1)])
def test_issue_2400_a_height_that_rounding_made_is_no_reason(before, after):
    # The fit's own likelihood, or the answer's, is not what it is with care
    first = _verdict(5.0, "no finite maximum")
    kept = _fit_skeleton._back_from_a_limit(
        first,
        lambda: _rare_groups.Better(np.zeros(1), -4.0, before),
        lambda params: _verdict(4.0, "not proven"),
        lambda one: after,
    )
    assert kept is first


def test_a_law_of_the_users_own_is_held_to_no_limit_of_ours():
    class Exponential_(type(surv.Exponential)):
        __module__ = "mine"

    x, tr, Z, _ = _RARE[2]
    data = _covariate_data(Z, x=x, tr=tr)
    kind, params = "Proportional Hazard", [1e-9, 0.4]
    asked = [
        (kind, dist, data, params)
        for dist in (surv.Exponential, Exponential_("Exponential"))
    ]
    for law in (_rare_groups.rare_groups, _rare_groups.all_rare):
        assert law(*asked[0]) is not None and law(*asked[1]) is None
    data = _covariate_data(Z, x=x, tr=tr, n=[1] * 6)
    assert _rare_groups._frame(kind, surv.Exponential, data) is not None
    mine = Exponential_("Exponential")
    assert _rare_groups._frame(kind, mine, data) is None
    assert _rare_groups.better_answer(kind, mine, data, params) is None


@pytest.mark.parametrize("fitter", [surv.ExponentialPH, surv.ExponentialAFT])
def test_issue_2400_the_limits_are_asked_where_the_peaks_do_not_know_the_ends(
    fitter, monkeypatch
):
    # With the shape held the peaks are found along the coefficients, and say
    # nothing of what the likelihood comes to as the parameters run off
    # (``knows_the_ends``): that there are ``peaks`` is no reason not to ask
    ((data, limit),) = [
        (data, limit)
        for of, data, limit in _AT_SOME
        if of is surv.ExponentialPH
    ]
    found, limits, back = [], [], []
    rare_groups = _fit_skeleton._Seen.rare_groups

    def asked(self, verdict, peaks):
        found.append(peaks)
        limits.append(rare_groups(self, verdict, peaks))
        return limits[-1]

    monkeypatch.setattr(_fit_skeleton._Seen, "rare_groups", asked)
    monkeypatch.setattr(
        _fit_skeleton, "better_answer", lambda *args: back.append(args)
    )
    with pytest.warns(UserWarning, match="higher in log-likelihood"):
        model = fitter.fit(**data)
    assert found[0] is not None and not knows_the_ends(found[0])
    assert limits[0]().limit.log_likelihood == pytest.approx(limit)
    assert model.maximum == "local maximum" and len(back) == 1


def test_issue_2400_two_peaks_of_no_curve_do_not_know_the_ends():
    # (those of a second look, or one left for the other: the limits are to
    # be asked with them too)
    def place(fun):
        return SimpleNamespace(res=SimpleNamespace(x=np.zeros(2), fun=fun))

    seen = SimpleNamespace(natural=lambda u: u)
    peaks = _fit_skeleton._Seen.peaks_of(seen, place(4.0), place(5.0))
    assert [top.log_likelihood for top in peaks] == [-4.0, -5.0]
    assert not knows_the_ends(peaks)
    # Each of the two reasons is enough: that the highest value is not known,
    # and that these are of no curve
    assert peaks.highest == np.inf
    peaks.highest = -4.0
    assert not knows_the_ends(peaks)
    curve = type(peaks)(peaks)
    assert not knows_the_ends(curve)
    curve.highest = -4.0
    assert knows_the_ends(curve)


@pytest.mark.parametrize(
    "bound, unlimited", [((None, None), True), ((-2.0, 2.0), False)]
)
def test_issue_2400_no_search_back_past_limits_on_a_coefficient(
    bound, unlimited
):
    # (it knows of no limits, and could go past them)
    data, verdict = _level_verdict(1e-9)
    back = []

    def searched_back(first, peaks, whole):
        back.append(first)
        return first, peaks

    seen = SimpleNamespace(
        data=data,
        fitter=surv.WeibullPH,
        fixed={},
        rare_groups=lambda one, peaks: None,
        back_from_a_limit=searched_back,
    )
    start = np.zeros(3)
    bounds = [(0, None), (0, None), bound]
    held, there, left = _fit_skeleton._Seen.held(
        seen, verdict, start, None, None, bounds, unlimited
    )
    assert held.maximum == "no finite maximum"
    assert there is start and left is None
    assert len(back) == unlimited and all(one is held for one in back)
