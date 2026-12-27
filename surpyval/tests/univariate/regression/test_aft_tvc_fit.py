r"""
Time-varying-covariate *fitting* for accelerated failure time.

Unlike the proportional/additive-hazards families (whose ``fit_tvc`` reshapes
the episodes into independent left-truncated rows and reuses the ordinary MLE),
AFT rescales the time axis, so a subject's likelihood depends on its
*accumulated* accelerated age across intervals and needs a bespoke likelihood.
These tests pin the properties that make that likelihood correct:

* a single-interval fit is identical to the ordinary ``AFT.fit``;
* splitting a subject into equal-covariate contiguous episodes leaves the fit
  unchanged (accelerated age accrues the same either way);
* a genuine time-varying effect is recovered;
* the covariance is the exact information of the *custom* likelihood, and
  data with no finite maximum warn (#555);
* a likelihood-ratio bound on a parameter is where a fit with it held
  there is the critical value away (#2017);
* the ordinary AFT/PH fits -- the shared MLE code -- are untouched.
"""

import warnings

import numpy as np
import pytest
from scipy.stats import chi2

import surpyval as sp
from surpyval import WeibullAFT, WeibullPH
from surpyval.tests._helpers import finite_difference_covariance, no_warnings
from surpyval.univariate.regression.accelerated_failure_time import (
    aft_tvc_fit,
)
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    fit_anyway,
)


def _plain_data(seed=0, n=400):
    rng = np.random.default_rng(seed)
    Z = rng.normal(0, 1, n)
    x = np.abs(rng.weibull(1.5, n) * 10 * np.exp(-0.3 * Z)) + 0.5
    c = np.zeros(n, dtype=int)
    return Z, x, c


def test_single_interval_equals_ordinary_aft():
    Z, x, c = _plain_data()
    n = x.shape[0]
    plain = WeibullAFT.fit(x=x, Z=Z.reshape(-1, 1), c=c)
    tvc = WeibullAFT.fit_tvc(
        np.arange(n), np.zeros(n), x, np.zeros(n, dtype=int), Z.reshape(-1, 1)
    )
    assert np.allclose(plain.params, tvc.params, atol=1e-2)
    assert tvc.is_tvc
    assert tvc.n_subjects == n


def test_equal_covariate_split_is_identity():
    Z, x, c = _plain_data(seed=1, n=300)
    n = x.shape[0]
    one = WeibullAFT.fit_tvc(
        np.arange(n), np.zeros(n), x, np.zeros(n, dtype=int), Z.reshape(-1, 1)
    )
    i, xl, xr, cc, Zr = [], [], [], [], []
    for s in range(n):
        mid = x[s] / 2
        i += [s, s]
        xl += [0.0, mid]
        xr += [mid, x[s]]
        cc += [1, 0]
        Zr += [[Z[s]], [Z[s]]]  # SAME covariate on both halves
    split = WeibullAFT.fit_tvc(
        np.array(i), np.array(xl), np.array(xr), np.array(cc), np.array(Zr)
    )
    assert np.allclose(one.params, split.params, atol=1e-3)


def test_recovers_time_varying_effect():
    rng = np.random.default_rng(2)
    N = 4000
    true_beta = 0.8
    lam, k = 8.0, 1.4
    switch = rng.uniform(1.0, 4.0, size=N)
    E = -np.log(rng.uniform(size=N))
    psi_target = lam * E ** (1.0 / k)  # baseline age at the event
    phi_after = np.exp(true_beta)
    T = np.where(
        psi_target <= switch,
        psi_target,
        switch + (psi_target - switch) / phi_after,
    )
    i, xl, xr, c, Z = [], [], [], [], []
    for s in range(N):
        if T[s] <= switch[s]:
            i += [s]
            xl += [0.0]
            xr += [T[s]]
            c += [0]
            Z += [[0.0]]
        else:
            i += [s, s]
            xl += [0.0, switch[s]]
            xr += [switch[s], T[s]]
            c += [1, 0]
            Z += [[0.0], [1.0]]
    m = WeibullAFT.fit_tvc(
        np.array(i), np.array(xl), np.array(xr), np.array(c), np.array(Z)
    )
    assert abs(float(m.phi_params[0]) - true_beta) < 0.1


def test_confidence_bounds_use_the_custom_likelihood():
    # The covariance is a numerical Hessian of model.model.neg_ll(model.data,
    # ...). Because the fit binds the accumulated-age likelihood onto the
    # result's fitter, the diagonal must be finite and positive -- i.e. the
    # bounds reflect the TVC likelihood, not the independent-rows one.
    rng = np.random.default_rng(3)
    n = 500
    Z = rng.normal(0, 1, n)
    x = np.abs(rng.weibull(1.5, n) * 10 * np.exp(-0.4 * Z)) + 0.5
    i, xl, xr, c, Zr = [], [], [], [], []
    for s in range(n):
        mid = x[s] * 0.5
        i += [s, s]
        xl += [0.0, mid]
        xr += [mid, x[s]]
        c += [1, 0]
        Zr += [[Z[s]], [Z[s] + 0.1]]
    m = WeibullAFT.fit_tvc(
        np.array(i), np.array(xl), np.array(xr), np.array(c), np.array(Zr)
    )
    cov = m.covariance()
    assert cov.shape == (3, 3)
    assert np.all(np.isfinite(np.diag(cov))) and np.all(np.diag(cov) > 0)


def test_information_criteria_use_subject_counts():
    # aic_c's finite-sample term must use the subject count, not the (larger)
    # episode-row count; with two episodes per subject the two would differ.
    Z, x, _ = _plain_data(seed=4, n=200)
    n = x.shape[0]
    i, xl, xr, c, Zr = [], [], [], [], []
    for s in range(n):
        mid = x[s] * 0.5
        i += [s, s]
        xl += [0.0, mid]
        xr += [mid, x[s]]
        c += [1, 0]
        Zr += [[Z[s]], [Z[s]]]
    m = WeibullAFT.fit_tvc(
        np.array(i), np.array(xl), np.array(xr), np.array(c), np.array(Zr)
    )
    assert m.n_subjects == n
    k = m.k
    expected_aic_c = m.aic() + (2 * k**2 + 2 * k) / (n - k - 1)
    assert np.isclose(m.aic_c(), expected_aic_c)


def test_from_df_and_timeline_match_arrays():
    import pandas as pd

    Z, x, _ = _plain_data(seed=5, n=150)
    n = x.shape[0]
    rows = []
    tl_i, tl_x, tl_Z, tl_c = [], [], [], []
    for s in range(n):
        mid = x[s] * 0.5
        rows.append((s, 0.0, mid, 1, Z[s]))
        rows.append((s, mid, x[s], 0, Z[s] + 0.2))
        # timeline: entry, change, exit
        tl_i += [s, s, s]
        tl_x += [0.0, mid, x[s]]
        tl_Z += [[Z[s]], [Z[s] + 0.2], [Z[s] + 0.2]]
        tl_c += [1, 1, 0]
    df = pd.DataFrame(rows, columns=["id", "xl", "xr", "c", "z"])
    m_df = WeibullAFT.fit_tvc_from_df(
        df, i_col="id", xl_col="xl", xr_col="xr", c_col="c", Z_cols="z"
    )
    m_arr = WeibullAFT.fit_tvc(
        df["id"].values,
        df["xl"].values,
        df["xr"].values,
        df["c"].values,
        df["z"].values.reshape(-1, 1),
    )
    assert np.allclose(m_df.params, m_arr.params)
    assert m_df.feature_names == ["z"]
    m_tl = WeibullAFT.fit_tvc_timeline(
        np.array(tl_i), np.array(tl_x), np.array(tl_Z), np.array(tl_c)
    )
    assert np.allclose(m_tl.params, m_arr.params, atol=1e-4)


def test_553_timeline_from_df_equals_counting_process_fit():
    # The AFT family had fit_tvc_timeline but not its DataFrame form,
    # which the PH, AH and PO families and Cox have (#553). A timeline is
    # the same data as its start-stop rows, so the fits are the same.
    import pandas as pd

    Z, x, _ = _plain_data(seed=7, n=120)
    n = x.shape[0]
    mid = x * 0.4
    ss = pd.DataFrame(
        {
            "id": np.repeat(np.arange(n), 2),
            "xl": np.column_stack([0 * x, mid]).ravel(),
            "xr": np.column_stack([mid, x]).ravel(),
            "c": np.tile([1, 0], n),
            "z": np.column_stack([Z, Z + 0.3]).ravel(),
            "n": 1,
        }
    )
    tl = pd.DataFrame(
        {
            "id": np.repeat(np.arange(n), 3),
            "time": np.column_stack([0 * x, mid, x]).ravel(),
            "z": np.column_stack([Z, Z + 0.3, Z + 0.3]).ravel(),
            "c": np.tile([1, 1, 0], n),
            "n": 1,
        }
    )
    m_ss = WeibullAFT.fit_tvc_from_df(ss, "id", "xl", "xr", "c", "z", "n")
    m_tl = WeibullAFT.fit_tvc_timeline_from_df(tl, "id", "time", "z", "c", "n")
    np.testing.assert_allclose(m_tl.params, m_ss.params, rtol=1e-10)
    np.testing.assert_allclose(m_tl.covariance(), m_ss.covariance(), rtol=1e-8)
    assert m_tl.is_tvc and m_tl.feature_names == ["z"]
    # options reach the fit: fixed and center, and a formula for Z_cols
    fixed = WeibullAFT.fit_tvc_timeline_from_df(
        tl, "id", "time", None, "c", formula="z", fixed={"z": 0.1}
    )
    assert fixed.params[-1] == 0.1 and fixed.formula == "z"
    centred = WeibullAFT.fit_tvc_timeline_from_df(
        tl, "id", "time", "z", "c", center=True
    )
    assert centred.center is not None


def test_core_mle_unchanged():
    # The shared MLE path must be untouched: ordinary AFT and PH still fit and
    # give sensible parameters after the TVC mixin was added.
    Z, x, c = _plain_data(seed=6, n=300)
    aft = WeibullAFT.fit(x=x, Z=Z.reshape(-1, 1), c=c)
    ph = WeibullPH.fit(x=x, Z=Z.reshape(-1, 1), c=c)
    assert np.all(np.isfinite(aft.params)) and aft.params[0] > 0
    assert np.all(np.isfinite(ph.params))


def test_ph_has_no_custom_aft_likelihood():
    # AFT's fit_tvc must not leak onto PH/AH (they use the reshape mixin).
    assert aft_tvc_fit.AFTTVCFitMixin not in type(WeibullPH).__mro__


def _contiguous_tvc_data(seed=3, n=60):
    rng = np.random.default_rng(seed)
    rows_i, rows_xl, rows_xr, rows_c, rows_z = [], [], [], [], []
    for i in range(n):
        z = rng.normal()
        t = rng.exponential(np.exp(0.3 * z)) * 5
        change = 0.5 * t
        rows_i += [i, i]
        rows_xl += [0.0, change]
        rows_xr += [change, t]
        rows_c += [1, 0]
        rows_z += [[z], [z + 0.5]]
    return (
        np.array(rows_i),
        np.array(rows_xl),
        np.array(rows_xr),
        np.array(rows_c),
        np.array(rows_z),
    )


def test_delayed_entry_is_refused():
    # The accumulated-age likelihood integrates the covariate path from 0;
    # pre-entry covariates are unobserved, and the fit used to silently
    # drop the missing exposure (shifting every window by +5 returned
    # bit-identical parameters, #258).
    i, xl, xr, c, Z = _contiguous_tvc_data()
    with pytest.raises(ValueError, match="enters observation"):
        WeibullAFT.fit_tvc(i, xl + 5.0, xr + 5.0, c, Z)


def test_gapped_intervals_are_refused():
    i, xl, xr, c, Z = _contiguous_tvc_data()
    xl_gap = xl.copy()
    # Open a gap before each subject's second interval.
    second = np.arange(1, len(xl), 2)
    xl_gap[second] = xl_gap[second] + 0.25 * (xr[second] - xl[second])
    with pytest.raises(ValueError, match="gap between observation"):
        WeibullAFT.fit_tvc(i, xl_gap, xr, c, Z)


def test_contiguous_from_zero_still_fits():
    i, xl, xr, c, Z = _contiguous_tvc_data()
    m = WeibullAFT.fit_tvc(i, xl, xr, c, Z)
    assert np.all(np.isfinite(m.params))


def _two_interval_data(seed, n, no_events_level=False):
    """Each subject's covariate steps up by 0.3 at 40% of its life; a
    second covariate is 1 on a random half of the subjects or, with
    ``no_events_level``, on exactly the censored ones."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(0, 1, n)
    x = np.abs(rng.weibull(1.5, n) * 10 * np.exp(-0.3 * Z)) + 0.5
    censored = rng.uniform(size=n) < 0.3
    level = censored if no_events_level else rng.integers(0, 2, n)
    i = np.repeat(np.arange(n), 2)
    xl = np.column_stack([0 * x, 0.4 * x]).ravel()
    xr = np.column_stack([0.4 * x, x]).ravel()
    c = np.column_stack([np.ones(n), censored]).ravel().astype(int)
    Zr = np.column_stack(
        [np.column_stack([Z, Z + 0.3]).ravel(), np.repeat(level, 2)]
    ).astype(float)
    return i, xl, xr, c, Zr


@pytest.mark.parametrize("name", ["WeibullAFT", "LogNormalAFT"])
def test_555_a_level_with_no_events_warns_once(name):
    # The time-varying AFT fit had no runaway check: the coefficient of a
    # level with no events stopped at -9.4 (Weibull) or -6.8 (LogNormal)
    # in silence. Such data are refused before the search, and where the
    # fit is wanted all the same it warns as the ordinary fit does.
    data = _two_interval_data(0, 60, True)
    with pytest.raises(NoFiniteMaximumError, match="'coef_1' grows"):
        no_warnings(getattr(sp, name).fit_tvc, *data)
    with warnings.catch_warnings(record=True) as w, fit_anyway():
        warnings.simplefilter("always")
        getattr(sp, name).fit_tvc(*data)
    assert len(w) == 1, [str(a.message) for a in w]
    assert str(w[0].message).startswith(
        "No finite maximum: the likelihood keeps increasing as "
        "coefficient(s) [1]"
    )
    assert w[0].filename == __file__


def _stepped_up(failed_after):
    """Subjects whose stress steps from 0 to 1 half way through, and their
    failures: of those that step up, ``failed_after`` of them."""
    rng = np.random.default_rng(2)
    n, steps = 40, np.arange(40) % 2 == 1
    T = np.round(10 * rng.weibull(2.0, n), 1) + 0.5
    c = (T > 12).astype(int)
    c[np.flatnonzero(steps)[failed_after:]] = 1
    return (
        np.repeat(np.arange(n), 2),
        np.column_stack([0 * T, T / 2]).ravel(),
        np.column_stack([T / 2, T]).ravel(),
        np.column_stack([np.ones(n, int), c]).ravel(),
        np.column_stack([0.0 * steps, steps]).ravel()[:, None],
    )


@pytest.mark.parametrize(
    "name", ["WeibullAFT", "LogNormalAFT", "GammaAFT", "NormalAFT"]
)
def test_a_step_after_which_nothing_failed_is_refused(name):
    # The accelerated age is a sum over the episodes, and those at the
    # higher stress are all of subjects still running
    fitter = getattr(sp, name)
    data = _stepped_up(0)
    with pytest.raises(NoFiniteMaximumError, match="'coef_0' grows"):
        no_warnings(fitter.fit_tvc, *data)
    # from any baseline, at a lower and lower effect
    with fit_anyway(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fitter.fit_tvc(*data)
    for scale in (0.8, 1.3):
        baseline = np.asarray(model.params[:-1]) * scale
        values = [
            float(model.model.neg_ll(model.data, *baseline, -move))
            for move in (0.0, 0.5, 1.0, 2.0, 4.0)
        ]
        assert np.all(np.diff(values) < 0)
    # with failures after the step, or the effect given, there is a maximum
    assert (
        no_warnings(fitter.fit_tvc, *_stepped_up(8)).maximum in PASSED_CHECKS
    )
    given = no_warnings(fitter.fit_tvc, *data, fixed={"coef_0": -1.0})
    assert given.maximum in PASSED_CHECKS


@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize(
    "name", ["WeibullAFT", "LogNormalAFT", "ExponentialAFT"]
)
def test_555_the_covariance_is_the_exact_information(name, center):
    # The covariance was a numerical Hessian, 2e-4 to 1e-3 (relative to
    # the standard errors) from a Richardson-extrapolated one; it is now
    # the exact information, which agrees with that to 1e-6. An ordinary
    # fit gives no warning.
    model = no_warnings(
        getattr(sp, name).fit_tvc, *_two_interval_data(1, 200), center=center
    )
    assert model._information is not None
    cov, ref = finite_difference_covariance(model)
    se = np.sqrt(np.diag(ref))
    np.testing.assert_allclose(
        cov / np.outer(se, se), ref / np.outer(se, se), rtol=0, atol=2e-6
    )


@pytest.mark.parametrize(
    "name, center",
    [
        ("WeibullAFT", False),
        ("LogNormalAFT", False),
        ("GammaAFT", False),
        ("WeibullAFT", True),
    ],
)
def test_2017_a_parameter_s_bound_is_of_the_fit_s_own_likelihood(name, center):
    # The fit is searched on centred covariates and moved to Z = 0, and
    # the bounds on the parameters it reports read the likelihood at the
    # centred ones still: on this data WeibullAFT's 95% bounds on alpha
    # had drops of 4.23 and 1.25 for 3.84, and the other parameters' of
    # 4.24, with no warning. A fit with the parameter held at the bound
    # says how far the likelihood drops there.
    fitter = getattr(sp, name)
    data = _two_interval_data(1, 60)
    model = no_warnings(fitter.fit_tvc, *data, center=center)
    for p in model.parameter_names:
        ends = no_warnings(model.param_cb, p, method="lr")
        for end in ends:
            held = fitter.fit_tvc(*data, fixed={p: end}, center=center)
            drop = 2 * (held.neg_ll() - model.neg_ll())
            assert drop == pytest.approx(chi2.ppf(0.95, 1), rel=1e-5), p


@pytest.mark.parametrize("name", ["WeibullAFT", "LogNormalAFT"])
def test_a_refusal_at_z_0_says_that_there_is_no_maximum(name):
    """Units idle for a while (z one higher) and then run until each failed:
    the idling did not age them, so its coefficient runs off. Far from 0 the
    refusal spoke of the covariates' place alone."""
    idle = np.array([3, 40, 11, 90, 25, 60, 7, 130])
    ran = np.array([5, 9, 7, 12, 8, 6, 10, 11])
    data = {
        "i": np.repeat(np.arange(8), 2),
        "xl": np.c_[0 * idle, idle].ravel(),
        "xr": np.c_[idle, idle + ran].ravel(),
        "c": np.tile([1, 0], 8),
        "Z": 500 + np.tile([1.0, 0.0], 8)[:, None],
    }
    fitter = getattr(sp, name)
    with pytest.raises(sp.utils.no_maximum.NoFiniteMaximumError) as info:
        fitter.fit_tvc(**data)
    said = str(info.value)
    assert said.startswith("No finite maximum")
    assert "coefficient(s) [0] grow without bound" in said
    # (every unit failed: a stretch that ends before is no survivor)
    assert "survivors" not in said
    with pytest.warns(UserWarning, match="No finite maximum"):
        model = fitter.fit_tvc(**data, center=True)
    assert model.maximum == "no finite maximum"
