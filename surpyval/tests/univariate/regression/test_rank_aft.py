"""Rank-based (Gehan and log-rank) semi-parametric AFT regression.

R's ``aftgee`` (``aftsrr``, ``scripts/reference/reference_r_rank_aft.R``)
is compared in ``test_against_r_rank_aft`` where the two definitions
agree (the smoothing held at aftgee's; its log-rank risk sets leave each
event out). The estimator is also checked from first principles:

- the Gehan estimate minimises a convex loss that is a linear programme:
  the exact LP minimiser (``scipy.optimize.linprog``) is found on small
  data with censoring and tied times, the step estimating function
  changes sign across it, and the smoothed estimate tends to it as the
  smoothing covariance shrinks, inside a bound proved from the loss;
- the log-rank estimate is the fixed point of iterated weighted Gehan
  fits: the same iteration on exact LPs gives the fixed point the
  smoothed one tends to;
- the step estimating functions change sign across the reported
  estimates;
- with no censoring and a symmetric error the Gehan estimate agrees with
  least squares on the log times, in expectation over seeded data sets;
- on one large censored data set it agrees with ``BuckleyJames``, which
  estimates the same coefficients;
- the standard errors are checked against a simulation's spread and
  coverage in ``calibration/test_coverage_rank_aft.py``.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from surpyval import BuckleyJames, RankAFT
from surpyval.tests._helpers import counted_regression_data
from surpyval.univariate.regression import RankAFTModel
from surpyval.univariate.regression.rank_aft import rank_aft as ra
from surpyval.univariate.regression.regression_data import NoLikelihoodError

REFERENCE = (
    Path(__file__).parents[2] / "reference" / "data" / "rank_aft_r.json"
)


def _data(N, seed, censor_hi=15.0, rounding=1, errors="normal"):
    """``log T = 1 + gamma'Z + eps`` with ``gamma = (0.5, -1)``, ``Z`` a
    binary and a uniform covariate, uniform censoring on (1, censor_hi),
    times rounded to ``rounding`` decimals (ties). Returns ``x, Z, c``
    and the textbook slope ``gamma``."""
    rng = np.random.default_rng(seed)
    Z = np.column_stack(
        [rng.binomial(1, 0.5, N), rng.uniform(-1, 1, N)]
    ).astype(float)
    if errors == "normal":
        eps = 0.5 * rng.normal(size=N)
    else:
        eps = 0.5 * np.log(rng.exponential(size=N))
    T = np.exp(1.0 + Z @ [0.5, -1.0] + eps)
    C = rng.uniform(1.0, censor_hi, N)
    x = np.minimum(T, C)
    if rounding is not None:
        x = np.round(x, rounding)
    return x, Z, (T > C).astype(int), np.array([0.5, -1.0])


def _arrays(x, Z, c):
    return np.log(x), (c == 0).astype(float), Z, np.ones(len(x))


# -- the Gehan estimate and its linear programme -----------------------------


def test_gehan_lp_is_the_minimiser_of_the_loss():
    x, Z, c, _ = _data(40, 11)
    assert 0.2 < c.mean() < 0.5 and np.unique(x).size < x.size
    Y, d, Z, w = _arrays(x, Z, c)
    g = ra.gehan_lp(Y, d, Z, w)
    best = ra.gehan_loss(g, Y, d, Z, w)
    # The loss written out pair by pair, independently of the sorted sums.
    e = Y - Z @ g
    pairs = (d[:, None] * np.maximum(e[None, :] - e[:, None], 0.0)).sum()
    assert best == pytest.approx(pairs, rel=1e-12)
    rng = np.random.default_rng(0)
    for _ in range(200):
        trial = g + rng.normal(0, 0.05, 2)
        assert ra.gehan_loss(trial, Y, d, Z, w) >= best - 1e-9
    # The step estimating function (the loss's gradient) changes sign
    # across the minimiser along each coefficient.
    for k in range(2):
        step = 1e-6 * np.eye(2)[k]
        below = ra.gehan_function(g - step, Y, d, Z, w)[k]
        above = ra.gehan_function(g + step, Y, d, Z, w)[k]
        assert below <= 0 <= above


def test_smoothed_gehan_tends_to_the_lp_as_the_smoothing_shrinks():
    # The smoothed loss exceeds the exact one by at most
    # sum_ij delta_i r_ij phi(0) (E(d + rN)^+ - d^+ <= r / sqrt(2 pi)), so
    # at the smoothed minimiser the exact loss is within that of the LP's.
    x, Z, c, _ = _data(40, 11)
    Y, d, Z, w = _arrays(x, Z, c)
    g_lp = ra.gehan_lp(Y, d, Z, w)
    best = ra.gehan_loss(g_lp, Y, d, Z, w)
    G0 = ra._start_gamma(Z, w)
    gaps, bounds, dist = [], [], []
    for s in (1.0, 1e-2, 1e-4):
        G = s * G0
        g = ra._fit_gamma(Y, d, Z, w, "gehan", 1e-8, 200, G, update=False)[0]
        L = np.linalg.cholesky(G)
        ev = d == 1
        r = np.linalg.norm((Z[ev, None, :] - Z[None, :, :]) @ L, axis=2).sum()
        gaps.append(ra.gehan_loss(g, Y, d, Z, w) - best)
        bounds.append(r / np.sqrt(2 * np.pi))
        dist.append(np.max(np.abs(g - g_lp)))
    assert all(0 <= gp <= b for gp, b in zip(gaps, bounds))
    assert gaps[-1] < 1e-2 * gaps[0]
    # Within a twentieth of a standard error of the LP at the smallest.
    model = RankAFT.fit(x, Z, c=c)
    assert np.all(dist[-1] < 0.05 * model.standard_errors())


def test_smoothed_gehan_is_close_to_the_lp_estimate():
    x, Z, c, _ = _data(100, 12, errors="extreme")
    Y, d, Z, w = _arrays(x, Z, c)
    g_lp = ra.gehan_lp(Y, d, Z, w)
    model = RankAFT.fit(x, Z, c=c)
    assert model.converged
    assert np.all(np.abs(-model.beta - g_lp) < 0.25 * model.standard_errors())


def test_smoothed_estimate_is_a_root_and_the_step_function_changes_sign():
    x, Z, c, _ = _data(100, 12, errors="extreme")
    Y, d, Z, w = _arrays(x, Z, c)
    for weights, step in (
        ("gehan", ra.gehan_function),
        ("logrank", ra.logrank_function),
    ):
        model = RankAFT.fit(x, Z, c=c, rank_weights=weights)
        g = -model.beta
        G = model._smoothing
        if weights == "gehan":
            U = ra.smoothed_gehan(g, Y, d, Z, w, G)[1]
            scale = np.abs(ra.smoothed_gehan(g, Y, d, Z, w, G)[2]).max()
        else:
            s = ra._smoothed_sums(g, Y, d, Z, w, ra._chol(G))
            U = (s["U"] / s["R"][:, None]).sum(axis=0)
            scale = np.abs(s["H"] / s["R"][:, None, None]).sum(axis=0).max()
        # The smoothed function is zero to well within a hundredth of a
        # standard error's worth of its slope.
        assert np.all(np.abs(U) < 1e-2 * scale * model.standard_errors())
        for k in range(2):
            h = 0.5 * model.standard_errors()[k] * np.eye(2)[k]
            assert step(g - h, Y, d, Z, w)[k] < 0 < step(g + h, Y, d, Z, w)[k]


# -- log-rank: iterated weighted Gehan fits ----------------------------------


def _lp_step(g, Y, d, Z, w):
    """One exact weighted Gehan fit, the weights 1 / R at ``g``."""
    R, _ = ra._at_or_above(Y - Z @ g, w, Z)
    return ra.gehan_lp(Y, d, Z, w, np.where(d == 1, w / R, 0.0))


def _iterated_lp(Y, d, Z, w, g=None):
    """The exact iteration of weighted Gehan fits, from ``g`` (the exact
    Gehan estimate when ``None``), to its fixed point; ``None`` if it has
    not settled in 50 steps."""
    g = ra.gehan_lp(Y, d, Z, w) if g is None else g
    for _ in range(50):
        new = _lp_step(g, Y, d, Z, w)
        if np.allclose(new, g, rtol=0.0, atol=1e-10):
            return new
        g = new
    return None


def test_logrank_is_near_the_exact_iterations_fixed_points():
    # The unsmoothed log-rank function has several exact roots close
    # together. They are found here by the exact iteration of weighted
    # Gehan LPs from several starts: the exact Gehan estimate, the
    # reported estimate, and the reported estimate moved one standard
    # error either way along each coefficient (a start that has not
    # settled in 50 steps is left out; at least one must settle).
    #
    # The bound: induced smoothing evaluates the estimating function at
    # the coefficients plus a normal perturbation with the estimate's own
    # covariance, one standard error in each coefficient, so the smoothed
    # root is displaced from the exact roots by a fraction of that (up to
    # about 0.3 of one on 100 units, over 40 seeded data sets). The check
    # is that the reported estimate is within that one standard error of
    # the nearest exact root. The strong check is the limit: at a
    # ten-thousandth of the smoothing the smoothed root is itself an exact
    # fixed point to a hundredth of a standard error (one exact weighted
    # Gehan fit from it barely moves it), and the exact iteration from it
    # settles within a twentieth of a standard error.
    x, Z, c, _ = _data(100, 12, errors="extreme")
    Y, d, Z, w = _arrays(x, Z, c)
    model = RankAFT.fit(x, Z, c=c, rank_weights="logrank")
    assert model.converged
    se = model.standard_errors()
    g = -model.beta
    starts = [None, g] + [
        g + s * se[k] * np.eye(2)[k] for k in range(2) for s in (-1.0, 1.0)
    ]
    roots = [
        r
        for r in (_iterated_lp(Y, d, Z, w, s0) for s0 in starts)
        if r is not None
    ]
    assert roots, "no start settled"
    nearest = min(np.max(np.abs(r - g) / se) for r in roots)
    assert nearest < 1.0
    small = ra._fit_gamma(
        Y, d, Z, w, "logrank", 1e-8, 500, 1e-4 * model._smoothing, False
    )
    assert small[4]
    g_s = small[0]
    assert np.all(np.abs(_lp_step(g_s, Y, d, Z, w) - g_s) < 0.01 * se)
    g_s_fix = _iterated_lp(Y, d, Z, w, g_s)
    assert g_s_fix is not None
    assert np.all(np.abs(g_s_fix - g_s) < 0.05 * se)


def test_bootstrap_counts_refits_that_did_not_settle(monkeypatch):
    x, Z, c, _ = _data(60, 21)
    model = RankAFT.fit(x, Z, c=c)
    orig = ra._fit_gamma

    def unsettled(*args, **kwargs):
        return orig(*args, **kwargs)[:4] + (False,)

    monkeypatch.setattr(ra, "_fit_gamma", unsettled)
    with pytest.warns(
        UserWarning,
        match=r"5 of the 5 bootstrap refits did not converge and are kept",
    ):
        model.param_cb(method="bootstrap", n_boot=5, random_state=1)


# -- agreement with other estimators ----------------------------------------


def test_no_censoring_symmetric_errors_agrees_with_least_squares():
    # Both are unbiased for the slope with symmetric errors and no
    # censoring: their mean difference over seeded data sets is within
    # three Monte Carlo standard errors of zero.
    rng = np.random.default_rng(31)
    reps, N = 60, 80
    diff = np.empty((reps, 2))
    for r in range(reps):
        Z = np.column_stack([rng.binomial(1, 0.5, N), rng.uniform(-1, 1, N)])
        Y = 1.0 + Z @ [0.5, -1.0] + rng.logistic(0, 0.3, N)
        X = np.column_stack([np.ones(N), Z])
        ols = np.linalg.lstsq(X, Y, rcond=None)[0][1:]
        diff[r] = -RankAFT.fit(np.exp(Y), Z).beta - ols
    mcse = diff.std(axis=0, ddof=1) / np.sqrt(reps)
    assert np.all(np.abs(diff.mean(axis=0)) < 3 * mcse)


def test_agrees_with_buckley_james_on_the_same_data():
    x, Z, c, gamma = _data(1000, 5, rounding=None)
    rank = RankAFT.fit(x, Z, c=c)
    lr = RankAFT.fit(x, Z, c=c, rank_weights="logrank")
    bj = BuckleyJames.fit(x, Z, c=c)
    for m in (rank, lr, bj):
        assert np.all(np.abs(m.beta + gamma) < 3 * rank.standard_errors())
    assert np.all(np.abs(rank.beta - bj.beta) < 2 * rank.standard_errors())
    assert np.all(np.abs(lr.beta - bj.beta) < 2 * rank.standard_errors())


# -- the API -----------------------------------------------------------------


def test_counts_equal_repeated_rows():
    x, Z, n, c = counted_regression_data()
    a = RankAFT.fit(x, Z, c=c, n=n)
    b = RankAFT.fit(
        np.repeat(x, n), np.repeat(Z, n, axis=0), c=np.repeat(c, n)
    )
    np.testing.assert_allclose(a.beta, b.beta, rtol=1e-6)
    np.testing.assert_allclose(
        a.standard_errors(), b.standard_errors(), rtol=1e-6
    )


def test_row_order_does_not_matter():
    x, Z, c, _ = _data(60, 3)
    perm = np.random.default_rng(1).permutation(60)
    a = RankAFT.fit(x, Z, c=c)
    b = RankAFT.fit(x[perm], Z[perm], c=c[perm])
    assert np.array_equal(a.beta, b.beta)


def test_predictions_read_the_residual_km():
    x, Z, c, _ = _data(200, 4)
    m = RankAFT.fit(x, Z, c=c)
    t = np.array([1.0, 3.0, 8.0])
    sf = m.sf(t, [1.0, 0.0])
    assert np.all(np.diff(sf) <= 0) and np.all((0 <= sf) & (sf <= 1))
    np.testing.assert_allclose(m.ff(t, [1.0, 0.0]), 1 - sf)
    np.testing.assert_allclose(m.Hf(t, [1.0, 0.0]), -np.log(sf))
    q = m.qf(0.3, [1.0, 0.0])
    assert m.ff(q, [1.0, 0.0]) >= 0.3
    # A positive coefficient shortens life.
    assert m.sf(5.0, [0.0, 1.0]) < m.sf(5.0, [0.0, 0.0])


def test_param_cb_wald_and_bootstrap():
    x, Z, c, _ = _data(150, 6)
    m = RankAFT.fit(x, Z, c=c)
    wald = m.param_cb()
    np.testing.assert_allclose(
        wald,
        np.column_stack(
            [
                m.beta - 1.959964 * m.standard_errors(),
                m.beta + 1.959964 * m.standard_errors(),
            ]
        ),
        rtol=1e-6,
    )
    lower = m.param_cb("coef_0", bound="lower")
    assert lower == pytest.approx(
        m.beta[0] - 1.644854 * m.standard_errors()[0], rel=1e-6
    )
    boot = m.param_cb(method="bootstrap", n_boot=40, random_state=1)
    assert np.all(boot[:, 0] < m.beta) and np.all(m.beta < boot[:, 1])
    with pytest.raises(ValueError, match="no likelihood"):
        m.param_cb("coef_0", method="lr")
    table = m.summary()
    np.testing.assert_allclose(table["se(coef)"], m.standard_errors())
    with pytest.raises(NoLikelihoodError):
        m.aic()


def test_refusals():
    x, Z, c, _ = _data(30, 7)
    with pytest.raises(ValueError, match="rank_weights"):
        RankAFT.fit(x, Z, c=c, rank_weights="peto")
    with pytest.raises(ValueError, match="positive"):
        RankAFT.fit(np.r_[0.0, x[1:]], Z, c=c)
    with pytest.raises(ValueError, match="at least one event"):
        RankAFT.fit(x, Z, c=np.ones(30))
    with pytest.raises(ValueError, match="right-censored"):
        RankAFT.fit(x, Z, c=np.r_[-1, c[1:]])


def test_aliased_column():
    x, Z, c, _ = _data(60, 8)
    Z3 = np.column_stack([Z, np.ones(60)])
    with pytest.warns(UserWarning, match="cannot be estimated"):
        m = RankAFT.fit(x, Z3, c=c)
    assert np.isnan(m.beta[2]) and np.isnan(m.standard_errors()[2])
    np.testing.assert_allclose(m.beta[:2], RankAFT.fit(x, Z, c=c).beta)


def test_fit_from_df_and_serialisation():
    x, Z, c, _ = _data(80, 9)
    df = pd.DataFrame({"x": x, "c": c, "a": Z[:, 0], "b": Z[:, 1]})
    m = RankAFT.fit_from_df(df, "x", ["a", "b"], c_col="c")
    np.testing.assert_allclose(m.beta, RankAFT.fit(x, Z, c=c).beta)
    assert m.parameter_names == ["a", "b"]
    back = RankAFTModel.from_json(m.to_json())
    np.testing.assert_allclose(back.beta, m.beta)
    np.testing.assert_allclose(back.covariance(), m.covariance())
    np.testing.assert_allclose(
        back.sf([2.0, 5.0], df[["a", "b"]].iloc[:2]),
        m.sf([2.0, 5.0], df[["a", "b"]].iloc[:2]),
    )


# -- R -----------------------------------------------------------------------


def _held(ref):
    """SurPyval's smoothed root with the smoothing held at aftgee's
    (identity / n), and its sandwich standard errors."""
    x = np.array(ref["x"], dtype=float)
    Z = np.array(ref["Z"], dtype=float)
    delta = np.array(ref["delta"], dtype=float)
    Gamma = np.eye(Z.shape[1]) / len(x)
    gamma, V, _, _, converged = ra._fit_gamma(
        np.log(x),
        delta,
        Z,
        np.ones(len(x)),
        ref["rank_weights"],
        # (solved to the last digits: the default 1e-5 of a smoothing
        # standard deviation is coarse here, where the smoothing is wide)
        1e-13,
        2000,
        Gamma=Gamma,
        update=False,
    )
    assert converged
    return gamma, np.sqrt(np.diag(V))


def _smoothed_logrank_root(ref, own_pair):
    """The induced-smoothed log-rank function written out pair by pair,
    smoothing identity / n, solved; ``own_pair`` keeps each event in its
    own risk set (RankAFT) or leaves out every pair with equal residuals
    and covariates, which aftgee's 0 / 0 -> 0 does."""
    from scipy.optimize import root
    from scipy.special import ndtr

    Y = np.log(np.array(ref["x"], dtype=float))
    Z = np.array(ref["Z"], dtype=float)
    d = np.array(ref["delta"]) == 1
    r = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1) / len(Y))

    def U(g):
        e = Y - Z @ g
        D = e[None, :] - e[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            H = ndtr(D / r)
        H[np.isnan(H)] = 1.0 if own_pair else 0.0
        S = H @ Z / H.sum(axis=1)[:, None]
        return ((Z - S) * d[:, None]).sum(axis=0)

    sol = root(U, np.array(ref["coef"]), tol=1e-12)
    # (at the root to rounding: the function's terms are of order 1)
    assert np.max(np.abs(U(sol.x))) < 1e-9 * d.sum()
    return sol.x


def test_against_r_rank_aft():
    # aftgee 1.2.1's aftsrr(eqType = "is"), compared where the definitions
    # agree (scripts/reference/reference_r_rank_aft.R says how they
    # differ): the smoothing held at aftgee's, identity / n. Gehan: the
    # coefficients to 1e-8 (aftgee solves to 1e-12), the closed-form
    # sandwich standard errors (ISCF) to 5%. Log-rank: aftgee leaves each
    # event out of its own risk set, so a written-out smoothed log-rank
    # function reproduces aftgee's root with that convention and
    # SurPyval's with its own.
    refs = json.loads(REFERENCE.read_text())
    for name, ref in refs["cases"].items():
        gamma, se = _held(ref)
        coef = np.array(ref["coef"])
        if ref["rank_weights"] == "gehan":
            # R reports the textbook slope, the same as gamma here.
            np.testing.assert_allclose(
                gamma, coef, rtol=1e-8, atol=0, err_msg=name
            )
            np.testing.assert_allclose(
                se, ref["se"], rtol=5e-2, atol=0, err_msg=name
            )
        else:
            np.testing.assert_allclose(
                _smoothed_logrank_root(ref, own_pair=False),
                coef,
                rtol=1e-8,
                atol=0,
                err_msg=name,
            )
            np.testing.assert_allclose(
                _smoothed_logrank_root(ref, own_pair=True),
                gamma,
                rtol=1e-8,
                atol=0,
                err_msg=name,
            )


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
        model = RankAFT.fit(x=x, Z=Z, c=c)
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
