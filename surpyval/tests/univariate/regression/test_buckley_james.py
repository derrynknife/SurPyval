"""Buckley-James semi-parametric AFT regression.

The model is ``log T = gamma'Z + eps`` with an unspecified error distribution,
fit under right-censoring by the Buckley-James imputation iteration.
Coefficients are reported in surpyval's accelerated-failure convention (the
negative of the textbook ``gamma``), so a positive coefficient shortens life --
matching ``WeibullAFT``/``LogNormalAFT``.
"""

import json
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import surpyval as sp
from surpyval import BuckleyJames, LogNormalAFT
from surpyval.tests._helpers import counted_regression_data
from surpyval.univariate.regression.buckley_james import buckley_james


def _aft_data(N, seed, gamma=(0.8, -0.5), mu=1.5, sigma=0.6, cens_mu=2.2):
    """``log T = mu + gamma'Z + eps`` with normal errors and independent
    right-censoring. Returns the surpyval-convention coefficients ``-gamma``.
    """
    rng = np.random.default_rng(seed)
    gamma = np.asarray(gamma, dtype=float)
    Z = rng.uniform(-1, 1, size=(N, gamma.size))
    Y = mu + Z @ gamma + rng.normal(0, sigma, N)
    T = np.exp(Y)
    C = np.exp(rng.normal(cens_mu, 0.8, N))
    c = (T > C).astype(int)
    x = np.minimum(T, C)
    return x, Z, c, -gamma


def test_no_censoring_equals_ols():
    # With no censoring the imputation is a no-op, so BJ is exactly the
    # least-squares slope of log(x) on Z (negated for the AFT sign).
    rng = np.random.default_rng(0)
    N = 500
    Z = rng.uniform(-1, 1, size=(N, 2))
    Y = 2.0 + Z @ [0.7, -0.4] + rng.normal(0, 0.5, N)
    x = np.exp(Y)
    m = BuckleyJames.fit(x, Z)
    X = np.column_stack([np.ones(N), Z])
    ols_slope = np.linalg.lstsq(X, Y, rcond=None)[0][1:]
    assert np.allclose(m.beta, -ols_slope, atol=1e-6)
    assert m.converged and m.n_iter == 1


def test_recovers_coefficients_under_censoring():
    x, Z, c, beta = _aft_data(6000, 1)
    m = BuckleyJames.fit(x, Z, c=c)
    assert m.converged
    assert np.allclose(m.beta, beta, atol=0.06)


def test_agrees_with_lognormal_aft():
    # For normal errors the semi-parametric BJ should track the parametric
    # LogNormal AFT in both sign and magnitude.
    x, Z, c, beta = _aft_data(6000, 2)
    bj = BuckleyJames.fit(x, Z, c=c)
    la = LogNormalAFT.fit(x=x, Z=Z, c=c)
    la_beta = la.params[la.k_dist :]
    assert np.allclose(bj.beta, la_beta, atol=0.06)


def test_positive_coefficient_shortens_life():
    # Direct convention check: a larger positive coefficient must lower
    # survival at fixed time (accelerated failure).
    x, Z, c, beta = _aft_data(4000, 3)
    m = BuckleyJames.fit(x, Z, c=c)
    # beta[0] is negative here (gamma[0] positive), so raising covariate 0
    # should *raise* survival. Compare two covariate vectors.
    t = np.array([5.0])
    hi_cov = m.sf(t, [1.0, 0.0])
    lo_cov = m.sf(t, [-1.0, 0.0])
    # sign of the effect follows sign of beta[0]
    if m.beta[0] < 0:
        assert hi_cov > lo_cov
    else:
        assert hi_cov < lo_cov


def test_sf_is_monotone_and_bounded():
    x, Z, c, beta = _aft_data(3000, 4)
    m = BuckleyJames.fit(x, Z, c=c)
    t = np.linspace(0.5, 60.0, 80)
    sf = m.sf(t, [0.3, -0.2])
    assert np.all(sf >= 0) and np.all(sf <= 1)
    assert np.all(np.diff(sf) <= 1e-12)
    assert np.allclose(m.ff(t, [0.3, -0.2]), 1 - sf)


def test_counts_equivalent_to_repeated_rows():
    x, Z, c, beta = _aft_data(1200, 5)
    m_rep = BuckleyJames.fit(
        np.repeat(x, 2), np.repeat(Z, 2, axis=0), c=np.repeat(c, 2)
    )
    m_cnt = BuckleyJames.fit(x, Z, c=c, n=np.full(x.size, 2))
    assert np.allclose(m_rep.beta, m_cnt.beta, atol=1e-4)


def test_single_covariate():
    x, Z, c, beta = _aft_data(2000, 6, gamma=(0.7,))
    m = BuckleyJames.fit(x, Z[:, 0], c=c)
    assert m.beta.shape == (1,)
    assert np.allclose(m.beta, beta, atol=0.08)


def test_bootstrap_bounds_bracket_estimate():
    x, Z, c, beta = _aft_data(2000, 7)
    m = BuckleyJames.fit(x, Z, c=c)
    ci = m.param_cb(n_boot=120, random_state=0)
    assert ci.shape == (2, 2)
    assert np.all(ci[:, 0] <= m.beta) and np.all(m.beta <= ci[:, 1])
    assert np.all(ci[:, 0] <= ci[:, 1])


def test_rejects_non_right_censoring():
    x, Z, c, beta = _aft_data(200, 8)
    bad = c.copy()
    bad[:3] = -1  # left-censored
    with pytest.raises(ValueError, match="only observed"):
        BuckleyJames.fit(x, Z, c=bad)


def test_rejects_non_positive_times():
    rng = np.random.default_rng(9)
    Z = rng.uniform(-1, 1, size=(50, 2))
    x = rng.uniform(-1, 1, size=50)  # some non-positive
    with pytest.raises(ValueError, match="must be positive"):
        BuckleyJames.fit(x, Z)


def test_648_refuses_data_with_no_event():
    # It reported converged=True with the slope of the censoring times.
    x, Z, c, beta = _aft_data(50, 8)
    with pytest.raises(ValueError, match=r"needs at least one event \(c=0\)"):
        BuckleyJames.fit(x, Z, c=np.ones(50))


# --- fit_from_df ----------------------------------------------------------


def test_fit_from_df_matches_array_fit():
    x, Z, c, beta = _aft_data(3000, 10)
    df = pd.DataFrame({"t": x, "c": c, "age": Z[:, 0], "dose": Z[:, 1]})
    m_df = BuckleyJames.fit_from_df(
        df, x_col="t", Z_cols=["age", "dose"], c_col="c"
    )
    m_arr = BuckleyJames.fit(x, Z, c=c)
    assert m_df.feature_names == ["age", "dose"]
    assert np.allclose(m_df.beta, m_arr.beta)
    pred = m_df.sf([2.0, 5.0], df[["age", "dose"]].iloc[[0]])
    assert pred.shape == (2,)


def test_fit_from_df_formula():
    x, Z, c, beta = _aft_data(3000, 11)
    df = pd.DataFrame({"t": x, "c": c, "age": Z[:, 0], "dose": Z[:, 1]})
    m = BuckleyJames.fit_from_df(
        df, x_col="t", formula="age + dose", c_col="c"
    )
    assert "age" in m.feature_names and "dose" in m.feature_names
    assert np.allclose(m.beta, beta, atol=0.08)


# ---------------------------------------------------------------------------
# Counts are frequency weights in the bootstrap.
# ---------------------------------------------------------------------------


def test_buckley_james_bootstrap_equals_expanded_data():
    x, Z, n, c = counted_regression_data()
    a = BuckleyJames.fit(x, Z, c=c, n=n)
    b = BuckleyJames.fit(
        np.repeat(x, n), np.repeat(Z, n, axis=0), c=np.repeat(c, n)
    )
    np.testing.assert_allclose(
        a.param_cb(random_state=3, n_boot=50),
        b.param_cb(random_state=3, n_boot=50),
    )


# ---------------------------------------------------------------------------
# #426: one covariate row per time.
# ---------------------------------------------------------------------------


def _buckley_james():
    rng = np.random.default_rng(2)
    Z = rng.normal(size=(100, 2))
    t = np.exp(2.0 - 0.5 * Z[:, 0] + 0.2 * Z[:, 1] + rng.normal(0, 0.5, 100))
    c = (t > 12).astype(int)
    return sp.BuckleyJames.fit(np.minimum(t, 12), Z, c=c)


def test_buckley_james_pairs_one_row_per_time():
    # It used to raise numpy's bare matmul error.
    model = _buckley_james()
    x = np.array([5.0, 10.0, 7.0])
    Z = np.array([[0.0, 1.0], [1.0, 0.0], [-1.0, 0.5]])
    alone = [model.sf(x[k : k + 1], Z[k])[0] for k in range(3)]
    np.testing.assert_allclose(model.sf(x, Z), alone, rtol=1e-15)
    np.testing.assert_allclose(model.ff(x, Z), 1 - np.array(alone))
    # One row is still used at every time.
    np.testing.assert_allclose(
        model.sf(x, Z[:1]), model.sf(x, Z[0]), rtol=1e-15
    )


def test_buckley_james_refuses_a_mismatched_z():
    model = _buckley_james()
    with pytest.raises(ValueError, match="3 covariate rows but there are 2"):
        model.sf([5.0, 10.0], np.zeros((3, 2)))
    # The width named as every regression names it (#657)
    with pytest.raises(
        ValueError, match=r"has 2 covariates \(coef_0, coef_1\)"
    ):
        model.sf([5.0, 10.0], [0.0, 1.0, 2.0])


def test_746_Hf_before_the_first_time_is_plus_zero():
    # sf is 1 before the first residual time; -log(1) was -0.0 (#746).
    x = np.array([1.0, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    Z = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1.0])
    model = BuckleyJames.fit(x, Z)
    H = model.Hf([0.0, 0.5], np.array([0.0]))
    assert np.all(H == 0) and not np.any(np.signbit(H))


def test_760_the_fit_does_not_depend_on_the_row_order():
    # The rows are fitted sorted by every column (as the parametric
    # regressions are, #728), so the fit is the same to the last digit in
    # any order, and so is its bootstrap, which resamples them. The
    # coefficients moved by 1e-16 with the order before, and the
    # bootstrap's draws with it.
    x, Z, c, _ = _aft_data(60, seed=4)
    n = np.random.default_rng(4).integers(1, 3, x.size)
    order = np.random.default_rng(5).permutation(x.size)
    a = BuckleyJames.fit(x, Z, c=c, n=n)
    b = BuckleyJames.fit(x[order], Z[order], c=c[order], n=n[order])
    np.testing.assert_array_equal(a.beta, b.beta)
    np.testing.assert_array_equal(
        a.param_cb(n_boot=20, random_state=1),
        b.param_cb(n_boot=20, random_state=1),
    )


# Buckley and James's (1979) variance, from R 4.3.3, rms 6.7.1:
# bj(Surv(week, arrest) ~ fin + age + prio, data = rossi), printed by
# scripts/reference/reference_r_buckley_james.R. R's coefficients
# (textbook sign, log T = gamma'Z + eps) and the slopes' block of `var`.
_RMS_BJ_GAMMA = np.array(
    [0.266328157686953948, 0.025344241919946980, -0.058774043790757936]
)
_RMS_BJ_VAR = np.array(
    [
        [0.02418624217610471083, 2.8799695227760654e-4, 3.0784702807382791e-4],
        [2.8799695227764676e-4, 2.2977723315884769e-4, 4.8833124734776718e-5],
        [3.0784702807383599e-4, 4.8833124734772043e-5, 4.6571511488600100e-4],
    ]
)


def _rossi_bj():
    from surpyval.datasets import load_rossi_static

    df = load_rossi_static()
    x, c = df["week"].values, 1 - df["arrest"].values
    return BuckleyJames.fit(x, df[["fin", "age", "prio"]].values, c=c)


def test_buckley_james_variance_is_rms_bj():
    # At R's coefficients the variance is R's, to rounding.
    from surpyval.univariate.regression.buckley_james.buckley_james import (
        bj_covariance,
    )

    Y, delta, Z, w = _rossi_bj()._data
    cov = bj_covariance(Y, delta, Z, w, _RMS_BJ_GAMMA)
    np.testing.assert_allclose(cov, _RMS_BJ_VAR, rtol=1e-12)


def test_buckley_james_wald_bound_is_coef_plus_or_minus_z_se():
    from scipy.stats import norm

    from surpyval.univariate.regression.buckley_james.buckley_james import (
        bj_covariance,
    )

    model = _rossi_bj()
    Y, delta, Z, w = model._data
    se = np.sqrt(np.diag(bj_covariance(Y, delta, Z, w, -model.beta)))
    # Within 1e-4 of R's at its own coefficients (which differ by 1e-4:
    # R averages a cycle of period 3, SurPyval one of period 2)
    np.testing.assert_allclose(se, np.sqrt(np.diag(_RMS_BJ_VAR)), rtol=1e-3)
    z = norm.ppf(0.975)
    two = model.param_cb(method="wald")
    np.testing.assert_allclose(
        two, model.beta[:, None] + np.array([-z, z]) * se[:, None]
    )
    # A one-sided bound at 0.025 is the end of the two-sided one at 0.05
    lower = model.param_cb(
        "coef_1", alpha_ci=0.025, method="wald", bound="lower"
    )
    np.testing.assert_allclose(lower, two[1, 0])
    upper = model.param_cb(method="wald", alpha_ci=0.025, bound="upper")
    np.testing.assert_allclose(upper, two[:, 1])


def test_buckley_james_wald_bound_with_counts_is_the_expanded_data():
    x, Z, c, _ = _aft_data(80, seed=3)
    n = np.random.default_rng(3).integers(1, 4, x.size)
    a = BuckleyJames.fit(x, Z, c=c, n=n)
    b = BuckleyJames.fit(np.repeat(x, n), np.repeat(Z, n, 0), np.repeat(c, n))
    np.testing.assert_allclose(a.beta, b.beta, rtol=1e-8)
    np.testing.assert_allclose(
        a.param_cb(method="wald"), b.param_cb(method="wald"), rtol=1e-8
    )


def test_buckley_james_wald_bound_of_an_aliased_column_is_nan():
    x, Z, c, _ = _aft_data(60, seed=7)
    Z3 = np.column_stack([Z, Z[:, 0] + Z[:, 1]])
    with pytest.warns(UserWarning, match="alias"):
        model = BuckleyJames.fit(x, Z3, c=c)
    out = model.param_cb(method="wald")
    assert np.isnan(out[2]).all() and np.isfinite(out[:2]).all()
    np.testing.assert_allclose(
        out[:2], BuckleyJames.fit(x, Z, c=c).param_cb(method="wald")
    )


# (data this small need not settle; the refusal is what is checked)
@pytest.mark.filterwarnings("ignore:Buckley-James did not converge")
def test_buckley_james_wald_bound_refuses_where_the_variance_does_not_exist():
    # Two observed rows for one coefficient: no degrees of freedom
    x = np.arange(1.0, 11.0)
    Z = (np.arange(10.0) % 3)[:, None]
    c = np.array([0, 0, 1, 1, 1, 1, 1, 1, 1, 1])
    model = BuckleyJames.fit(x, Z, c=c)
    with pytest.raises(ValueError, match="method='bootstrap'"):
        model.param_cb(method="wald")
    # A covariate that does not vary among the observed rows
    c = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    Z1 = np.where(c == 0, 1.0, np.arange(10.0))[:, None]
    with pytest.raises(ValueError, match="constant nor collinear"):
        BuckleyJames.fit(x, Z1, c=c).param_cb(method="wald")
    with pytest.raises(
        ValueError, match="not a maximum-likelihood estimate.*bootstrap"
    ):
        model.param_cb(method="lr")


def test_buckley_james_wald_bound_does_not_depend_on_the_units():
    # The variance's rank is judged with each column scaled, as the fit's
    # aliasing is: an age in units of 1e-7 years is the same fit, and its
    # bound the same bound in those units (the reviewer's case)
    from surpyval.datasets import load_rossi_static

    df = load_rossi_static()
    x, c = df["week"].values, 1 - df["arrest"].values
    Z = df[["fin", "age", "prio"]].values.astype(float)
    a = BuckleyJames.fit(x, Z, c=c).param_cb(method="wald")
    Z[:, 1] *= 1e7
    b = BuckleyJames.fit(x, Z, c=c).param_cb(method="wald")
    np.testing.assert_allclose(b[1] * 1e7, a[1], rtol=1e-6)


def _issue_1946_data():
    rng = np.random.default_rng(0)
    n = 60
    z = rng.normal(size=n)
    x = rng.weibull(1.5, n) * np.exp(0.5 * z)
    c = (rng.uniform(size=n) < 0.2).astype(int)
    return x, np.c_[z, z], c


@pytest.mark.parametrize("method", ["wald", "bootstrap"])
def test_issue_1946_table_of_bounds_says_which_row_is_aliased(method):
    """param_cb(None): the aliased coefficient's row is nan with one
    warning naming it (it was nan with none), the same warning as a bound
    asked on it by name; the other row is the one asked by name."""
    from surpyval.tests._helpers import aliased_answer

    x, Z, c = _issue_1946_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = BuckleyJames.fit(x=x, Z=Z, c=c)
    np.testing.assert_array_equal(model.aliased, [1])
    kw = {} if method == "wald" else {"n_boot": 20, "random_state": 0}
    for bound in ("two-sided", "lower"):
        table, other = aliased_answer(
            lambda: model.param_cb(None, bound=bound, method=method, **kw),
            ["coef_1"],
        )
        assert not any("coef_1" in text for text in other), other
        assert np.isnan(table[1]).all() and np.isfinite(table[0]).all()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            first = model.param_cb("coef_0", bound=bound, method=method, **kw)
        np.testing.assert_array_equal(table[0], first)
        named, _ = aliased_answer(
            lambda: model.param_cb("coef_1", bound=bound, method=method, **kw),
            ["coef_1"],
        )
        assert np.isnan(named).all()


# ---------------------------------------------------------------------------
# Equations without a solution
# ---------------------------------------------------------------------------
# Four units, the last still running at 10.
NO_SOLUTION = ([7, 4, 2, 10], [[2], [1], [2], [0]], [0, 0, 0, 1])


def _round_by_hand(slope):
    """One round of Buckley and James's iteration on ``NO_SOLUTION``, for the
    slope of the log age, written out: the running unit gets the mean of the
    residuals above its own, each with the jump of their Kaplan-Meier curve
    there, and a straight line is fitted."""
    x, Z, _ = NO_SOLUTION
    y, z = np.log(x), np.array(Z)[:, 0].astype(float)
    e = y - slope * z
    order = np.argsort(e[:3])
    survival, at_risk = 1.0, 4
    above, mass = 0.0, 0.0
    for i in order:
        # (with the running unit gone the rest share what is left)
        at_risk = np.sum(e[:3] >= e[i]) + (e[3] >= e[i])
        jump = survival / at_risk
        survival -= jump
        if e[i] > e[3]:
            above, mass = above + jump * e[i], mass + jump
    if mass:
        y[3] = slope * z[3] + above / mass
    return np.polyfit(z, y, 1)[0]


def test_no_slope_solves_the_equations_of_the_example():
    # A round is linear in the slope while no residual passes the running
    # unit's or another: between these slopes it is looked at on both ends.
    x, Z, _ = NO_SOLUTION
    y, z = np.log(x), np.array(Z)[:, 0]
    pairs = [(i, j) for i in range(4) for j in range(i) if z[i] != z[j]]
    cuts = np.sort([(y[i] - y[j]) / (z[i] - z[j]) for i, j in pairs])
    ends = np.concatenate([[cuts[0] - 50], cuts, [cuts[-1] + 50]])
    for a, b in zip(ends[:-1], ends[1:]):
        inside = np.array([a, b]) + (b - a) * np.array([1e-9, -1e-9])
        off = [_round_by_hand(v) - v for v in inside]
        assert off[0] * off[1] > 0
    assert all(abs(_round_by_hand(v) - v) > 1e-3 for v in cuts)


def test_a_cycle_is_not_said_to_have_converged():
    # It said converged=True: the middle of the two is no solution.
    x, Z, c = NO_SOLUTION
    with pytest.warns(UserWarning, match="did not converge") as said:
        model = BuckleyJames.fit(x, Z, c=c)
    assert model.converged is False
    # the estimate is as it was
    np.testing.assert_allclose(model.beta, 0.870508, atol=5e-7)
    # and the middle of the two that a round by hand goes between
    one = _round_by_hand(-model.beta[0])
    for _ in range(200):
        one = _round_by_hand(one)
    two = _round_by_hand(one)
    np.testing.assert_allclose(_round_by_hand(two), one, rtol=1e-10)
    with pytest.warns(UserWarning, match="did not converge"):
        fine = BuckleyJames.fit(x, Z, c=c, tol=1e-12, max_iter=1000)
    np.testing.assert_allclose(-fine.beta[0], 0.5 * (one + two), atol=1e-10)
    assert len(said) == 1
    message = str(said[0].message)
    assert "after 44 rounds" in message
    assert "back and forth between two values" in message
    assert f"up to {abs(one - two):.2g} apart in coef_0" in message
    low, high = np.ravel(model.param_cb(method="wald", alpha_ci=0.32))
    share = abs(one - two) / ((high - low) / 2 / norm.ppf(0.84))
    assert f"({share:.2g} of its standard error)" in message
    assert "their middle is reported" in message
    assert "Converged           : False (44 iters)" in str(model)
    again = sp.from_dict(json.loads(json.dumps(model.to_dict())))
    assert again.converged is False


def test_a_longer_cycle_is_named():
    seen = {}
    for seed in range(60):
        rng = np.random.default_rng([2, seed])
        Z = rng.normal(size=(30, 1))
        life = np.exp(0.5 * Z[:, 0] + rng.normal(size=30))
        end = rng.exponential(3, 30)
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            model = BuckleyJames.fit(
                np.minimum(life, end), Z, c=(life > end).astype(int)
            )
        said = [str(w.message) for w in said if "converge" in str(w.message)]
        assert len(said) <= (0 if model.converged else 1)
        if said and "round a cycle of" in said[0]:
            seen[seed] = said[0]
            assert model.n_iter == 100
            assert "the last of them is reported" in said[0]
    assert seen


def _warnings_of(found, se):
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        buckley_james._warn_not_converged(found, np.array([0, 2]), se)
    return [str(w.message) for w in said]


@pytest.mark.parametrize("count", [2, 3])
def test_a_cycle_is_warned_of_from_a_hundredth_of_a_standard_error(count):
    def found(apart):
        # the second coefficient moves by so much, the first not at all
        cycle = np.ones((count, 2))
        cycle[0, 1] += apart
        return buckley_james._Iteration(cycle[-1], 9, False, cycle)

    se = np.array([1e-3, 2.0])
    assert _warnings_of(found(0.0199), se) == []
    (said,) = _warnings_of(found(0.0201), se)
    assert "up to 0.02 apart in coef_2 (0.01 of its standard error)" in said
    # without a standard error the size of the cycle says nothing
    for none in (None, np.array([1.0, np.nan]), np.array([1.0, np.inf])):
        assert len(_warnings_of(found(1e-4), none)) == 1
    # one that still moves is no cycle
    moves = buckley_james._Iteration(np.ones(2), 9, False, None)
    assert len(_warnings_of(moves, se)) == 1


def test_a_small_cycle_is_quiet_and_not_converged():
    for seed in range(20):
        rng = np.random.default_rng([4, seed])
        Z = rng.normal(size=(200, 1))
        life = np.exp(0.5 * Z[:, 0] + rng.normal(size=200))
        end = rng.exponential(3, 200)
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            model = BuckleyJames.fit(
                np.minimum(life, end), Z, c=(life > end).astype(int)
            )
        if not model.converged and model.n_iter < 100:
            break
    # a round moves it, and by less than a hundredth of a standard error
    assert not model.converged and not said
    Y, delta, z, w = model._data
    found = buckley_james._fit_beta(Y, delta, z, w, 1e-5, 100)
    se = np.sqrt(buckley_james.bj_covariance(Y, delta, z, w, found.beta))
    assert 1e-5 < np.ptp(found.cycle) < 0.01 * se[0, 0]


def test_a_fit_stopped_early_says_that_it_still_moves():
    x, Z, c = NO_SOLUTION
    with pytest.warns(UserWarning, match="max_iter=2 rounds .* still move"):
        model = BuckleyJames.fit(x, Z, c=c, max_iter=2)
    assert not model.converged


def test_the_middle_of_a_cycle_can_be_a_solution_or_a_jump_over_0():
    solves = buckley_james._solves
    at, along = np.array([1.0, 2.0]), np.array([0.3, 0.0])
    # a solution there
    assert solves(lambda b: 1.5 * (at - b), at, along, 1e-5)
    # none, but the step jumps from one side of 0 to the other
    jump = np.array([0.2, 0.1])
    assert solves(
        lambda b: jump if b[0] < at[0] - 1e-7 else -2 * jump, at, along, 1e-5
    )
    # it jumps past 0, or not over it, or further off
    past = np.array([-0.2, 0.1])
    assert not solves(
        lambda b: jump if b[0] < at[0] else past, at, along, 1e-5
    )
    assert not solves(
        lambda b: jump if b[0] < at[0] else 2 * jump, at, along, 1e-5
    )
    assert not solves(
        lambda b: jump if b[0] < at[0] + 0.01 else -jump, at, along, 1e-5
    )


def test_the_refits_of_a_bootstrap_stay_quiet():
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(40, 1))
    life = np.exp(0.5 * Z[:, 0] + rng.normal(size=40))
    model = BuckleyJames.fit(np.minimum(life, 3), Z, c=(life > 3).astype(int))
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        model.param_cb(n_boot=100, random_state=1)
    assert not [w for w in said if "did not converge" in str(w.message)]
