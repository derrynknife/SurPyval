"""Gönen and Heller's concordance and Royston and Sauerbrei's D
(``surpyval.metrics.separation``), against R."""

import json
import math
import pickle

import numpy as np
import pytest
from scipy.stats import norm

import surpyval as sp
from surpyval.datasets import load_lung
from surpyval.metrics import (
    GonenHellerConcordance,
    RoystonD,
    gonen_heller_concordance,
    royston_d,
    separation,
)

# R 4.3.3, survival 3.5-8 and CPE 1.6.3 on the lung data with ph.ecog
# known (227 patients), coxph(Surv(time, status) ~ age + sex + ph.ecog)
# (Efron's ties): its coefficients and covariance, then
# phcpe2(coef, var, model.matrix(fit), CPE.SE = TRUE) (the same numbers as
# phcpe(fit, CPE.SE = TRUE)) and royston(fit).
R_COEF = [0.011066764560073482, -0.55261239570363097, 0.46372847537042766]
R_VAR = np.array(
    [
        [
            8.5884906896857856e-05,
            4.3099296152384503e-06,
            -1.8217297866439524e-04,
        ],
        [
            4.3099296152384503e-06,
            0.028136390165446477,
            -9.3008808545366674e-04,
        ],
        [
            -1.8217297866439524e-04,
            -9.3008808545366674e-04,
            0.012899795388833022,
        ],
    ]
)
R_CPE, R_CPE_SE = 0.62425143900319868, 0.021158278582374231
R_D, R_D_SE, R_R2D = (
    0.73959848208259105,
    0.13765976136866528,
    0.11550453205707831,
)
# coxph(Surv(time, status) ~ ph.ecog): five distinct scores for 227
# patients, so most pairs are tied.
R_ECOG_COEF, R_ECOG_VAR = 0.47594344950964984, 0.012853325964437523
R_ECOG_CPE, R_ECOG_SE = 0.58729386332988265, 0.019686372964177891
R_ECOG_D, R_ECOG_D_SE, R_ECOG_R2D = (
    0.60753287363138309,
    0.14483140490119586,
    0.080979682327994573,
)
# Fitted to the first 150 rows; royston(fit, newdata = the other 77).
R_TRAIN_COEF = [0.01680512141484989, -0.50297640232371033, 0.37792186021224561]
R_NEW_D, R_NEW_D_SE, R_NEW_R2D = (
    0.92221837979629717,
    0.27118100804474243,
    0.16877158158736641,
)


@pytest.fixture(scope="module")
def lung():
    df = load_lung().dropna(subset=["ph.ecog"]).reset_index(drop=True)
    x = df["time"].to_numpy(float)
    c = 1 - df["status"].to_numpy()  # status 1 is a death
    Z = df[["age", "sex", "ph.ecog"]].to_numpy(float)
    return df, x, c, Z


def test_gonen_heller_matches_cpe(lung):
    _, _, _, Z = lung
    res = gonen_heller_concordance(Z=Z, beta=R_COEF, cov=R_VAR)
    assert res == pytest.approx(R_CPE, rel=1e-12)
    assert res.se == pytest.approx(R_CPE_SE, rel=1e-10)


def test_gonen_heller_with_tied_scores_matches_cpe(lung):
    _, _, _, Z = lung
    res = gonen_heller_concordance(
        Z=Z[:, 2], beta=[R_ECOG_COEF], cov=[[R_ECOG_VAR]]
    )
    assert res == pytest.approx(R_ECOG_CPE, rel=1e-12)
    assert res.se == pytest.approx(R_ECOG_SE, rel=1e-10)


def test_gonen_heller_of_a_fitted_cox_model(lung):
    df, x, c, Z = lung
    cox = sp.CoxPH.fit(x, Z, c=c)
    res = gonen_heller_concordance(cox)
    # The fit agrees with R's to about 1e-9.
    assert res == pytest.approx(R_CPE, rel=1e-7)
    assert res.se == pytest.approx(R_CPE_SE, rel=1e-6)
    assert gonen_heller_concordance(cox, Z) == float(res)
    df = df.assign(censored=c)
    from_df = sp.CoxPH.fit_from_df(
        df, x_col="time", c_col="censored", Z_cols=["age", "sex", "ph.ecog"]
    )
    on_df = gonen_heller_concordance(from_df, df)
    assert on_df == pytest.approx(float(res), rel=1e-9)


def _pairwise(eta, Z, V):
    """CPE's ``coxcpe`` loop, written out pair by pair."""
    n = len(eta)
    h = 0.5 * np.std(eta, ddof=1) * n ** (-1 / 3)
    cpe = app = tot = 0.0
    rows = np.zeros(n)
    der = np.zeros(Z.shape[1])
    for i in range(n - 1):
        uu2 = 0.0
        for j in range(i + 1, n):
            d = eta[j] - eta[i]
            dji, dij = 1 + math.exp(d), 1 + math.exp(-d)
            cij, cji = norm.cdf(-d / h), norm.cdf(d / h)
            pdf = norm.pdf(d / h)
            u = cij / dji + cji / dij
            rows[i] += u
            rows[j] += u
            cpe += (d <= 0) / dji + (d > 0) / dij
            app += u
            uu2 += u * u
            xji = Z[j] - Z[i]
            der += -xji * (pdf / (dji * h) + cij * (dji - 1) / dji**2)
            der += xji * (pdf / (dij * h) + cji * (dij - 1) / dij**2)
        tot += (rows[i] + 0.5) ** 2 - 2 * uu2
    tot += (rows[-1] + 0.5) ** 2
    s2 = 2 / (n * (n - 1))
    app /= n
    der *= 2 / (n * (n - 1))
    v1 = s2 * tot - s2 * (
        0.25 * n
        + 4 * app * (2 * n * app + 0.5 * n)
        - 4 * n * n * app**2 / (n - 1)
    )
    v1 *= s2
    return 2 * cpe / (n * (n - 1)), math.sqrt(v1 + der @ V @ der)


def test_gonen_heller_against_its_pairwise_definition():
    rng = np.random.default_rng(883)
    Z = rng.normal(size=(40, 2))
    Z[5] = Z[6]  # a tie
    beta = np.array([0.8, -0.3])
    V = np.array([[0.05, 0.01], [0.01, 0.02]])
    k, se = _pairwise(Z @ beta, Z, V)
    res = gonen_heller_concordance(Z=Z, beta=beta, cov=V)
    assert res == pytest.approx(k, rel=1e-12)
    assert res.se == pytest.approx(se, rel=1e-10)


def test_gonen_heller_blocks_do_not_change_it(monkeypatch):
    rng = np.random.default_rng(884)
    Z = rng.normal(size=(301, 2))
    whole = gonen_heller_concordance(Z=Z, beta=[0.4, 1.1], cov=np.eye(2) / 50)
    monkeypatch.setattr(separation, "_BLOCK_PAIRS", 1000)
    blocks = gonen_heller_concordance(Z=Z, beta=[0.4, 1.1], cov=np.eye(2) / 50)
    assert blocks == pytest.approx(float(whole), rel=1e-13)
    assert blocks.se == pytest.approx(whole.se, rel=1e-12)


def test_gonen_heller_does_not_depend_on_the_coefficient_sign_convention():
    # Reversing the score reverses no pair's probability of concordance.
    Z = np.arange(10.0).reshape(-1, 1)
    a = gonen_heller_concordance(Z=Z, beta=[0.3], cov=[[0.01]])
    b = gonen_heller_concordance(Z=-Z, beta=[0.3], cov=[[0.01]])
    assert a == pytest.approx(float(b), rel=1e-14)
    assert a.se == pytest.approx(b.se, rel=1e-12)


def test_gonen_heller_result():
    res = gonen_heller_concordance(
        Z=[[0.0], [1.0], [2.0], [3.0]],
        beta=[0.5],
        cov=[[0.04]],
        alpha_ci=0.1,
        ci_method="logit",
    )
    assert isinstance(res, GonenHellerConcordance)
    assert 0 < res.ci[0] < float(res) < res.ci[1] < 1
    assert repr(res) == repr(float(res))
    again = pickle.loads(pickle.dumps(res))
    assert again == float(res) and again.se == res.se
    d = json.loads(json.dumps(res.to_dict()))
    assert d["metric"] == "gonen_heller_concordance" and d["n"] == 4
    assert "Gönen" in res.summary()


def test_gonen_heller_refusals(lung):
    df, x, c, Z = lung
    with pytest.raises(ValueError, match="'beta' and their covariance"):
        gonen_heller_concordance(Z=Z, beta=R_COEF)
    with pytest.raises(ValueError, match="one column per coefficient"):
        gonen_heller_concordance(Z=Z[:, :2], beta=R_COEF, cov=R_VAR)
    with pytest.raises(ValueError, match="'cov' must be 3 by 3"):
        gonen_heller_concordance(Z=Z, beta=R_COEF, cov=np.eye(2))
    with pytest.raises(ValueError, match="same score"):
        gonen_heller_concordance(Z=np.ones((5, 1)), beta=[1.0], cov=[[0.1]])
    with pytest.raises(ValueError, match="pairs of subjects"):
        gonen_heller_concordance(Z=[[1.0]], beta=[1.0], cov=[[0.1]])
    bad = Z.copy()
    bad[3, 0] = np.nan
    with pytest.raises(ValueError, match="1 row"):
        gonen_heller_concordance(Z=bad, beta=R_COEF, cov=R_VAR)
    with pytest.raises(ValueError, match="alpha_ci"):
        gonen_heller_concordance(Z=Z, beta=R_COEF, cov=R_VAR, alpha_ci=5)
    with pytest.raises(TypeError, match="beta="):
        gonen_heller_concordance(sp.Weibull.from_params([10.0, 2.0]))
    cox = sp.CoxPH.fit(x, Z, c=c)
    with pytest.raises(ValueError, match="not both"):
        gonen_heller_concordance(cox, beta=R_COEF, cov=R_VAR)
    strat = sp.CoxPH.fit(x, Z[:, [0, 2]], c=c, strata=Z[:, 1])
    with pytest.raises(ValueError, match="stratified"):
        gonen_heller_concordance(strat)


def _grid_score(seed=5, n=60):
    rng = np.random.default_rng(seed)
    Z = np.column_stack([rng.integers(0, 3, n), rng.integers(0, 2, n)])
    return (
        Z.astype(float),
        np.array([0.6, -0.8]),
        np.array([[0.03, 0.01], [0.01, 0.05]]),
    )


def test_gonen_heller_without_tied_pairs_is_the_mean_over_the_others():
    Z, beta, cov = _grid_score()
    res = gonen_heller_concordance(Z=Z, beta=beta, cov=cov, ties="exclude")
    eta, n = Z @ beta, len(Z)

    def ratio(b, w):
        """K, subject ``i`` counted ``w[i]`` times."""
        top = bottom = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                if tuple(Z[i]) != tuple(Z[j]):
                    gap = abs((Z[i] - Z[j]) @ b)
                    top += w[i] * w[j] / (1 + np.exp(-gap))
                    bottom += w[i] * w[j]
        return top / bottom, bottom

    one = np.ones(n)
    K, pairs = ratio(beta, one)
    assert np.unique(np.round(eta, 9)).size == 6  # (rows differ, so scores)
    assert res == pytest.approx(K, rel=1e-13)
    assert res.untied_pairs == pairs < n * (n - 1) / 2
    # Its variance: the slope in each subject's weight and in each
    # coefficient, by numerical derivatives
    h = 1e-5
    psi = [
        (ratio(beta, one + h * e)[0] - ratio(beta, one - h * e)[0]) / (2 * h)
        for e in np.eye(n)
    ]
    g = np.array(
        [
            (ratio(beta + h * e, one)[0] - ratio(beta - h * e, one)[0])
            / (2 * h)
            for e in np.eye(2)
        ]
    )
    var = np.sum(np.square(psi)) + g @ cov @ g
    assert res.se == pytest.approx(np.sqrt(var), rel=1e-6)
    # Leaving out the pairs at 1/2 can only raise it
    assert res > gonen_heller_concordance(Z=Z, beta=beta, cov=cov)
    assert "tied ones left out" in res.summary()
    assert res.to_dict()["untied_pairs"] == pairs
    assert res.to_dict()["smoothed"] is None


def test_gonen_heller_with_no_tied_pair_is_the_same_either_way():
    rng = np.random.default_rng(3)
    Z, beta, cov = rng.normal(size=(400, 2)), [0.5, -0.3], np.eye(2) * 0.01
    a = gonen_heller_concordance(Z=Z, beta=beta, cov=cov)
    b = gonen_heller_concordance(Z=Z, beta=beta, cov=cov, ties="exclude")
    assert (a, a.se, a.ci) == (b, b.se, b.ci) and b.untied_pairs is None
    # and the two standard errors, worked out differently, nearly agree
    K, se, _ = separation._untied(Z @ beta, Z, np.array(beta), cov)
    assert K == pytest.approx(a, rel=1e-12)
    assert se == pytest.approx(a.se, rel=0.03)


def test_gonen_heller_ties_equal_rows_whatever_the_rounding():
    Z, beta, cov = _grid_score()
    # A constant column of 1e6 adds rounding error and changes nothing
    wide = np.column_stack([Z, np.full(len(Z), 1e6 / 3)])
    V = np.zeros((3, 3))
    V[:2, :2] = cov
    a = gonen_heller_concordance(Z=Z, beta=beta, cov=cov, ties="exclude")
    b = gonen_heller_concordance(
        Z=wide, beta=[*beta, 0.7], cov=V, ties="exclude"
    )
    assert b.untied_pairs == a.untied_pairs
    assert b == pytest.approx(a, rel=1e-8)
    with pytest.raises(ValueError, match="ties"):
        gonen_heller_concordance(Z=Z, beta=beta, cov=cov, ties="drop")


def test_royston_d_matches_r(lung):
    _, x, c, Z = lung
    res = royston_d(x, c, Z @ R_COEF)
    assert res.D == pytest.approx(R_D, rel=1e-9)
    assert res.se == pytest.approx(R_D_SE, rel=1e-9)
    assert res.r2 == pytest.approx(R_R2D, rel=1e-9)
    assert float(res) == res.D


def test_royston_d_with_tied_scores_matches_r(lung):
    _, x, c, Z = lung
    res = royston_d(x, c, Z[:, 2] * R_ECOG_COEF)
    assert res.D == pytest.approx(R_ECOG_D, rel=1e-9)
    assert res.se == pytest.approx(R_ECOG_D_SE, rel=1e-9)
    assert res.r2 == pytest.approx(R_ECOG_R2D, rel=1e-9)


def test_royston_d_on_new_data_matches_r(lung):
    _, x, c, Z = lung
    res = royston_d(x[150:], c[150:], Z[150:] @ R_TRAIN_COEF)
    assert res.D == pytest.approx(R_NEW_D, rel=1e-9)
    assert res.se == pytest.approx(R_NEW_D_SE, rel=1e-9)
    assert res.r2 == pytest.approx(R_NEW_R2D, rel=1e-9)


def test_royston_d_depends_on_the_ranks_only(lung):
    _, x, c, Z = lung
    eta = Z @ R_COEF
    a = royston_d(x, c, eta)
    b = royston_d(x, c, np.exp(3 * eta))
    assert b.D == a.D and b.se == a.se
    flipped = royston_d(x, c, -eta)
    assert flipped.D == pytest.approx(-a.D, rel=1e-6)
    assert flipped.r2 == pytest.approx(a.r2, rel=1e-6)


def test_royston_d_counts_are_repeated_rows():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    c = np.array([0, 1, 0, 0, 1, 0])
    risk = np.array([0.9, 0.1, 0.5, -0.2, 0.3, -0.8])
    n = np.array([2, 1, 3, 1, 2, 1])
    a = royston_d(x, c, risk, n)
    b = royston_d(*(np.repeat(v, n) for v in (x, c, risk)))
    assert a.D == pytest.approx(b.D, rel=1e-12)
    assert a.n == 10 and a.events == 7


def test_royston_d_result_and_intervals():
    x = np.arange(1.0, 11.0)
    c = [0, 0, 1, 0, 0, 0, 1, 0, 0, 1]
    risk = [0.4, 1.7, 0.2, -0.5, 1.1, 0.9, -0.3, -1.0, 0.6, 0.1]
    res = royston_d(x, c, risk)
    assert isinstance(res, RoystonD)
    z = norm.ppf(0.975)
    assert res.ci == pytest.approx((res.D - z * res.se, res.D + z * res.se))
    # D's interval holds 0 here, so R2_D's starts at 0.
    assert res.ci[0] < 0 and res.r2_ci[0] == 0.0
    assert res.r2_ci[1] == pytest.approx(separation._r2_of(res.ci[1]))
    assert res.r2 == pytest.approx(
        (res.D**2 * np.pi / 8) / (np.pi**2 / 6 + res.D**2 * np.pi / 8)
    )
    again = pickle.loads(pickle.dumps(res))
    assert again == float(res) and again.r2_ci == res.r2_ci
    d = json.loads(json.dumps(res.to_dict()))
    assert d["metric"] == "royston_d" and d["events"] == 7
    assert "R2_D" in res.summary()


def test_royston_d_refusals():
    x, c, r = [1.0, 2.0, 3.0], [0, 1, 0], [0.3, 0.2, 0.1]
    with pytest.raises(ValueError, match="one value per row"):
        royston_d(x, c, r[:2])
    with pytest.raises(ValueError, match="right censored"):
        royston_d(x, [0, 2, 0], r)
    with pytest.raises(ValueError, match="at least one event"):
        royston_d(x, [1, 1, 1], r)
    with pytest.raises(ValueError, match="same risk score"):
        royston_d(x, c, [1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="'risk' has 1 missing"):
        royston_d(x, c, [0.3, np.nan, 0.1])
    with pytest.raises(ValueError, match="whole counts"):
        royston_d(x, c, r, [1, 0.5, 1])


def test_royston_d_ties_scores_that_differ_by_rounding(lung):
    _, x, c, Z = lung
    eta = Z @ R_COEF
    # Equal covariates, scores apart in the last bits
    nudged = eta * (1 + 1e-15 * np.cos(np.arange(eta.size)))
    tied = royston_d(x, c, nudged)
    assert tied.D == pytest.approx(R_D, rel=1e-9)
    apart = eta * (1 + 1e-6 * np.cos(np.arange(eta.size)))
    assert royston_d(x, c, apart).D != pytest.approx(R_D, rel=1e-9)
    with pytest.raises(ValueError, match="tie_tol"):
        royston_d(x, c, eta, tie_tol=-1.0)
