"""``CoxPH``'s full-likelihood route (``cox_npmle``): the proportional
hazards model with an NPMLE baseline per cause, for any censoring and
truncation.

The checks:

1. no covariates and no truncation: Hudgens, Satten and Longini's NPMLE
   of the cumulative incidences (``CompetingRisks``' NPMLE), CIFs to
   1e-6 and the same log-likelihood;
2. one cause: ``IntervalCoxPH`` (coefficients and baseline), with left
   truncation too;
3. one cause, no covariates: ``Turnbull``, with left and right
   truncation;
4. exact data: close to the cause-specific partial-likelihood Cox fit
   (``CoxPH`` per cause), within a tenth of a standard error;
5. an independent general-purpose optimiser over the full likelihood on a
   small mixed dataset gives the same maximum to 1e-6;

with the routing (what goes where, and that the partial-likelihood route
is unchanged), the derivatives, right truncation and serialisation.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

import surpyval as sp
from surpyval import CoxPH, IntervalCoxPH, Turnbull
from surpyval.univariate.regression import CoxNPMLEModel
from surpyval.univariate.regression.proportional_hazards import (
    _cs_npmle as engine,
)
from surpyval.univariate.regression.proportional_hazards.cox_npmle import (
    NPMLE,
)


def _mixed(rng, N, K, rc=True):
    """``N`` rows of ``K`` causes: exact (to 0.1), interval (whole
    units), left censored and, with ``rc``, right censored."""
    t = rng.weibull(1.5, N) * 5
    cause = rng.integers(0, K, N)
    kind = rng.integers(0, 4 if rc else 3, N)
    xl = np.where(
        kind == 0,
        np.round(t, 1),
        np.where(
            kind == 1,
            np.floor(t),
            np.where(kind == 2, -np.inf, np.round(0.6 * t, 1)),
        ),
    )
    xr = np.where(
        kind == 0,
        np.round(t, 1),
        np.where(
            kind == 1,
            np.floor(t) + 1,
            np.where(kind == 2, np.ceil(t), np.inf),
        ),
    )
    cause = np.where(kind == 3, -1, cause)
    c = np.where(
        cause < 0, 1, np.where(xl == xr, 0, np.where(np.isinf(xl), -1, 2))
    )
    x = np.column_stack([np.where(c == -1, xr, xl), np.where(c == 1, xl, xr)])
    labels = np.array(
        [None if k < 0 else "abc"[k] for k in cause], dtype=object
    )
    return x, c, labels


# ---------------------------------------------------------------------------
# Check 1: no covariates, no truncation = IntervalCompetingRisks
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("K, seed", [(2, 5), (3, 6), (2, 7)])
def test_no_covariates_equals_the_competing_risks_npmle(K, seed):
    rng = np.random.default_rng(seed)
    x, c, e = _mixed(rng, 60, K)
    model = CoxPH.fit(x, np.zeros((60, 0)), c=c, e=e)
    npmle = sp.CompetingRisks.fit(x, e, c=c)
    assert npmle.estimator == "NPMLE"
    assert model.estimator == NPMLE
    assert model.log_likelihood == pytest.approx(
        npmle.log_likelihood, abs=1e-6
    )
    finite = x[np.isfinite(x)]
    q = np.unique(np.concatenate([finite, finite + 0.05, [0.0, 100.0]]))
    for k in "abc"[:K]:
        np.testing.assert_allclose(
            model.cif(q, np.zeros(0), k), npmle.cif(q, k), atol=1e-6
        )
    np.testing.assert_allclose(
        model.ff(q, np.zeros(0)), npmle.ff(q), atol=1e-6
    )


# ---------------------------------------------------------------------------
# Check 2: one cause = IntervalCoxPH
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("truncate", [False, True])
def test_one_cause_equals_interval_cox(truncate):
    rng = np.random.default_rng(11)
    x, c, _ = _mixed(rng, 80, 1)
    Z = rng.normal(size=(80, 2))
    tl = None
    if truncate:
        start = np.where(c == -1, x[:, 1], x[:, 0])
        tl = np.where((rng.random(80) < 0.4) & (start > 0.3), 0.3, 0.0)
    model = CoxPH.fit(x, Z, c=c, tl=tl)
    ref = IntervalCoxPH.fit(x, Z, c=c, tl=tl)
    np.testing.assert_allclose(model.beta, ref.beta, atol=1e-6)
    assert model.log_likelihood == pytest.approx(ref.log_likelihood, abs=1e-8)
    q = np.linspace(0, 12, 97)
    for row in ([0.0, 0.0], [1.0, -0.5]):
        np.testing.assert_allclose(model.sf(q, row), ref.sf(q, row), atol=1e-6)
    np.testing.assert_allclose(
        model.standard_errors(), ref.standard_errors(), rtol=1e-4
    )


# ---------------------------------------------------------------------------
# Check 3: one cause, no covariates = Turnbull
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("which", ["none", "tl", "tr", "both"])
def test_one_cause_without_covariates_equals_turnbull(which):
    """Truncated samples as they arise: each unit has a window (entry at
    0.3 or none; the end of its study at 7 or 10), and only the units
    whose event fell inside it are in the data. The windows overlap, so
    the NPMLE exists."""
    rng = np.random.default_rng(3)
    N = 90
    x, c, _ = _mixed(rng, N, 1, rc=which in ("none", "tl"))
    start = np.where(c == -1, 0.0, x[:, 0])
    end = np.where(c == 1, x[:, 0], x[:, 1])
    tl = np.where(rng.random(N) < 0.5, 0.3, -np.inf)
    tr = np.where(rng.random(N) < 0.5, 7.0, 10.0)
    keep = np.ones(N, dtype=bool)
    kw = {}
    if which in ("tl", "both"):
        keep &= (start > tl) & ~((c == -1) & np.isfinite(tl))
        kw["tl"] = tl
    if which in ("tr", "both"):
        keep &= (end <= tr) & (c != 1)
        kw["tr"] = tr
    x, c = x[keep], c[keep]
    kw = {k: v[keep] for k, v in kw.items()}
    n = int(keep.sum())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model = CoxPH.fit(x, np.zeros((n, 0)), c=c, **kw)
        ref = Turnbull.fit(
            x,
            c=c,
            turnbull_estimator="Kaplan-Meier",
            tol=1e-14,
            max_iter=200000,
            **kw,
        )
    assert ref.npmle == "exists"
    q = np.unique(np.concatenate([ref.x, ref.x - 0.01]))
    q = q[q <= model.tau]
    np.testing.assert_allclose(model.sf(q, np.zeros(0)), ref.sf(q), atol=1e-6)


# ---------------------------------------------------------------------------
# Check 4: exact data = cause-specific Cox, as closely as the baselines
# allow
# ---------------------------------------------------------------------------
def test_exact_data_is_close_to_cause_specific_cox():
    """With exact, right-censored data the full likelihood treats each
    event time as a drop of a discrete survival curve (the grouped-data
    model of Prentice and Gloeckler 1978), where Cox's partial
    likelihood treats the baseline as a continuous hazard (Breslow).
    Both are consistent, and they differ by O(1/n): the tolerance is a
    tenth of each coefficient's standard error."""
    rng = np.random.default_rng(2026)
    N = 400
    Z = rng.normal(size=(N, 2))
    beta = np.array([[0.5, -0.3], [-0.4, 0.2]])
    t1 = rng.exponential(1 / (0.1 * np.exp(Z @ beta[0])))
    t2 = rng.exponential(1 / (0.08 * np.exp(Z @ beta[1])))
    cens = rng.uniform(0, 15, N)
    t = np.minimum(np.minimum(t1, t2), cens)
    e = np.where(t == cens, None, np.where(t1 < t2, "a", "b")).astype(object)
    # The full-likelihood route, called directly (exact data would take
    # the partial likelihood through CoxPH.fit).
    from surpyval.univariate.regression.proportional_hazards.cox_npmle import (
        fit_npmle,
        parse,
    )

    rows, causes, single = parse(t, Z, None, None, None, None, e, "refuse")
    full = fit_npmle(rows, causes, single)
    se = full.standard_errors().reshape(2, 2)
    for k, cause in enumerate(causes):
        c_k = np.where(e == cause, 0, 1)
        cox = CoxPH.fit(t, Z, c=c_k, tie_method="breslow")
        assert np.all(np.abs(full.betas[k] - cox.beta) < 0.1 * se[k])


# ---------------------------------------------------------------------------
# Check 5: an independent optimiser over the full likelihood
# ---------------------------------------------------------------------------
def _rows_atoms(model, x, c, e, tl, tr):
    """The atoms (and causes) that each row's outcome is made of, shape
    (rows, causes, atoms), and the atoms its window lets be seen, shape
    (rows, atoms). Neither depends on the parameters."""
    left, right = model.left, model.right
    causes = list(model.causes)
    seen = np.zeros((len(c), len(causes), right.size), dtype=bool)
    window = np.zeros((len(c), right.size), dtype=bool)
    for i in range(len(c)):
        lo, hi = (x[i, 0], x[i, 1])
        if c[i] == -1:
            lo = -np.inf
        if c[i] == 1:
            hi = np.inf
        inside = (right > lo) & (right <= hi) if lo < hi else right == lo
        inside |= (left == lo) & (right == hi) & (lo == hi)
        if c[i] == 1:
            inside = (right > lo) & (right <= tr[i])
        if c[i] == 1 or e[i] is None:
            seen[i] = inside
        else:
            seen[i, causes.index(e[i])] = inside
        window[i] = (left >= tl[i]) & (right <= tr[i])
    return seen, window


def _independent_loglik(betas, d, Z, center, seen, window):
    """The log-likelihood of the rows at the coefficients ``betas`` and the
    baseline ``d``, written out from the model's definition (each cause's
    probability on each atom, the window's probability), not from the
    engine: all rows at once."""
    z = np.reshape(Z, (len(seen), -1)) - center
    r = np.exp(z @ np.nan_to_num(betas).T)
    u = r[:, :, None] * d
    lam = u.sum(axis=1)
    # what is left just before each atom, all of which the last one takes
    S = np.exp(-(np.cumsum(lam, axis=1) - lam))
    drop = S * (1 - np.exp(-lam))
    drop[:, -1] = S[:, -1]
    share = np.divide(drop, lam, out=np.zeros_like(lam), where=lam > 0)
    mass = share[:, None, :] * u
    P = (mass * seen).sum(axis=(1, 2))
    Q = (mass.sum(axis=1) * window).sum(axis=1)
    return np.sum(np.log(P) - np.log(Q))


def _small_mixed():
    """24 rows of two causes with every censoring kind, delayed entry on
    some rows and right truncation on others."""
    rng = np.random.default_rng(20261115)
    N = 24
    x, c, e = _mixed(rng, N, 2)
    Z = np.tile([0.0, 1.0], N // 2)
    start = np.where(c == -1, x[:, 1], x[:, 0])
    tl = np.where((np.arange(N) % 4 == 1) & (start > 0.4), 0.4, -np.inf)
    end = np.where(c == 1, x[:, 0] + 1.0, x[:, 1])
    tr = np.where(np.arange(N) % 3 == 2, np.maximum(end, 8.0), np.inf)
    return x, c, e, Z, tl, tr


def test_independent_optimiser_finds_the_same_maximum():
    x, c, e, Z, tl, tr = _small_mixed()
    assert set(c) == {-1, 0, 1, 2}
    model = CoxPH.fit(x, Z, c=c, e=e, tl=tl, tr=tr)
    assert model.maximum == "not proven"
    rows = (Z, model.center, *_rows_atoms(model, x, c, e, tl, tr))
    ll_model = _independent_loglik(model.betas, model.d, *rows)
    assert ll_model == pytest.approx(model.log_likelihood, abs=1e-9)

    # Search over (betas, d >= 0) of the same support from a neutral
    # start, with the likelihood written out above.
    free = model.allowed.copy()
    L = free.shape[1] - 1
    on_last = np.flatnonzero(free[:, L])
    if on_last.size:
        free[on_last[0], L] = False
    K = len(model.causes)

    def nll(theta):
        d = np.zeros_like(model.d)
        d[free] = theta[K:]
        if on_last.size:
            d[on_last[0], L] = 1.0
        with np.errstate(all="ignore"):
            v = -_independent_loglik(theta[:K].reshape(K, 1), d, *rows)
        return v if np.isfinite(v) else 1e10

    n_free = int(free.sum())
    theta0 = np.concatenate([np.zeros(K), np.full(n_free, 0.05)])
    bounds = [(None, None)] * K + [(0.0, None)] * n_free
    best = None
    for _ in range(4):
        res = minimize(
            nll,
            theta0 if best is None else best.x,
            method="L-BFGS-B",
            bounds=bounds,
            options={
                "ftol": 1e-16,
                "gtol": 1e-11,
                "maxiter": 20000,
                "maxfun": 10**6,
            },
        )
        if best is not None and res.fun >= best.fun - 1e-13:
            best = res if res.fun < best.fun else best
            break
        best = res
    assert -best.fun == pytest.approx(model.log_likelihood, abs=1e-6)


# ---------------------------------------------------------------------------
# The engine's derivatives
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "seed, truncate, rc",
    [(0, False, True), (1, True, True), (2, False, False)],
)
def test_derivatives_agree_with_finite_differences(seed, truncate, rc):
    rng = np.random.default_rng(seed)
    N, K = 30, 2
    x, c, e = _mixed(rng, N, K, rc=rc)
    if not rc:
        x[-2:] = 20.0
        c[-2:] = 0
        e[-2:] = ["a", "b"]
    xl = np.where(c == -1, -np.inf, x[:, 0])
    xr = np.where(c == 1, np.inf, x[:, 1])
    cause = np.array([-1 if v is None else "ab".index(v) for v in e])
    tl = np.where(truncate & (rng.random(N) < 0.3), 0.1, -np.inf)
    tl = np.where(np.isfinite(xl) & (xl > 0.1), tl, -np.inf)
    tr = np.where(truncate & (rng.random(N) < 0.3), 25.0, np.inf)
    s = engine.build(xl, xr, cause, np.ones(N), tl, tr, K)
    lik = engine.Likelihood(s, rng.normal(size=(N, 2)))
    theta = lik.start(rng.normal(size=(K, 2)) * 0.3)
    theta[lik.n_beta :] *= rng.uniform(0.5, 1.5, theta.size - lik.n_beta)
    der = lik.derivatives(theta)
    assert der.value == pytest.approx(lik.value(theta), abs=1e-10)
    h = 1e-6
    g = np.zeros(theta.size)
    H = np.zeros((theta.size, theta.size))
    for i in range(theta.size):
        step = np.zeros(theta.size)
        step[i] = h
        g[i] = (lik.value(theta + step) - lik.value(theta - step)) / (2 * h)
        H[i] = (
            lik.derivatives(theta + step).grad
            - lik.derivatives(theta - step).grad
        ) / (2 * h)
    scale_g = np.max(np.abs(g))
    scale_H = np.max(np.abs(H))
    assert np.max(np.abs(g - der.grad)) < 1e-7 * scale_g
    assert np.max(np.abs(H - der.hess)) < 1e-6 * scale_H


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------
def test_exact_right_censored_left_truncated_keep_partial_likelihood():
    rng = np.random.default_rng(1)
    x = rng.exponential(5, 50)
    c = (rng.random(50) < 0.3).astype(int)
    Z = rng.normal(size=(50, 1))
    tl = np.where(rng.random(50) < 0.3, x / 3, 0.0)
    model = CoxPH.fit(x, Z, c=c, tl=tl)
    assert type(model).__name__ == "SemiParametricRegressionModel"
    assert model.estimator == "partial likelihood"


def test_causes_with_exact_data_are_the_cause_specific_partial_likelihood():
    from surpyval.univariate.competing_risks import (
        CompetingRisksProportionalHazards,
    )

    x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    Z = [[0], [1], [0], [1], [0], [1], [0], [1], [0], [1]]
    e = ["a", "b", "a", None, "b", "a", "a", None, "b", "a"]
    model = CoxPH.fit(x, Z, e=e)
    ref = CompetingRisksProportionalHazards.fit(x, Z, e)
    assert model.estimator == "partial likelihood"
    np.testing.assert_array_equal(model.betas, ref.betas)


@pytest.mark.parametrize(
    "kw",
    [
        {"c": [0, 0, 2, 0, 1, 0, 0, 1]},
        {"c": [0, 0, -1, 0, 1, 0, 0, 1]},
        {"tr": 20.0},
    ],
)
def test_interval_left_censored_right_truncated_take_full_likelihood(
    kw,
):
    x = np.array(
        [[1, 1], [2, 2], [2, 4], [3, 3], [4, 4], [5, 5], [6, 6], [7, 7]],
        dtype=float,
    )
    if kw.get("c", [0, 0, 0])[2] == -1:
        x[2] = [4, 4]
    Z = [0, 1, 0, 1, 0, 1, 0, 1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model = CoxPH.fit(x, Z, **kw)
    assert isinstance(model, CoxNPMLEModel)
    assert model.estimator == NPMLE
    assert "NPMLE" in repr(model)


def test_full_likelihood_route_refuses_strata_and_weights():
    x = [[0, 2], [1, 3], [2, 5], [5, 5]]
    with pytest.raises(ValueError, match="strata"):
        CoxPH.fit(x, [0, 1, 0, 1], c=[2, 2, 2, 0], strata=[0, 0, 1, 1])
    with pytest.raises(ValueError, match="'w'"):
        CoxPH.fit(x, [0, 1, 0, 1], c=[2, 2, 2, 0], w=[1, 2, 1, 1])


def test_masked_causes_are_refused_by_default_and_summed_on_request():
    x = [[0, 2], [1, 3], [2, 5], [4, 6], [3, 8], [6, 6], [7, 7], [1, 4]]
    c = [2, 2, 2, 2, 2, 0, 1, 2]
    e = ["a", "b", None, "a", "b", "a", None, "b"]
    Z = [0, 1, 0, 1, 0, 1, 0, 1]
    with pytest.raises(ValueError, match="masked"):
        CoxPH.fit(x, Z, c=c, e=e)
    model = CoxPH.fit(x, Z, c=c, e=e, masked="include")
    assert np.isfinite(model.log_likelihood)


# ---------------------------------------------------------------------------
# Right truncation: no curve past the window
# ---------------------------------------------------------------------------
def test_right_truncation_warns_and_gives_nan_past_the_window():
    rng = np.random.default_rng(4)
    t = rng.weibull(1.5, 40) * 4
    keep = t <= 6
    t = np.round(t[keep], 2)
    Z = rng.normal(size=t.size)
    with pytest.warns(UserWarning, match="cannot be told from these data"):
        model = CoxPH.fit(np.column_stack([t, t]), Z, c=0 * t, tr=6.0)
    assert model.tau == 6.0
    out = model.sf([1.0, 5.0, 6.5], [0.0])
    assert np.isfinite(out[:2]).all() and np.isnan(out[2])
    assert np.isnan(model.cif(7.0, [0.0], None)) if model.single else True


# ---------------------------------------------------------------------------
# The functions agree; saving and loading
# ---------------------------------------------------------------------------
def test_cifs_sum_to_ff_and_identities_hold():
    rng = np.random.default_rng(8)
    x, c, e = _mixed(rng, 50, 3)
    Z = rng.normal(size=(50, 1))
    model = CoxPH.fit(x, Z, c=c, e=e)
    q = np.linspace(0, 12, 50)
    total = sum(model.cif(q, [0.3], k) for k in model.causes)
    np.testing.assert_allclose(total, model.ff(q, [0.3]), atol=1e-12)
    np.testing.assert_allclose(
        model.Hf(q, [0.3]), -np.log(model.sf(q, [0.3])), atol=1e-12
    )
    assert np.all(np.diff(model.sf(q, [0.3])) <= 1e-15)


def test_round_trips_through_json_and_pickle():
    import pickle

    rng = np.random.default_rng(9)
    x, c, e = _mixed(rng, 40, 2)
    Z = rng.normal(size=(40, 2))
    model = CoxPH.fit(x, Z, c=c, e=e)
    for back in (
        sp.from_json(model.to_json()),
        pickle.loads(pickle.dumps(model)),
    ):
        q = np.linspace(0, 10, 21)
        for k in model.causes:
            np.testing.assert_array_equal(
                back.cif(q, [0.1, -0.2], k), model.cif(q, [0.1, -0.2], k)
            )
        np.testing.assert_array_equal(back.params, model.params)
        assert back.parameter_names == model.parameter_names


def test_bounds():
    rng = np.random.default_rng(10)
    x, c, e = _mixed(rng, 60, 2)
    Z = rng.normal(size=(60, 1))
    model = CoxPH.fit(x, Z, c=c, e=e)
    wald = model.param_cb("a: coef_0")
    lr = model.param_cb("a: coef_0", method="lr")
    assert wald[0] < model.params[0] < wald[1]
    assert lr[0] < model.params[0] < lr[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        band = model.cb(
            [2.0, 4.0], [0.0], "a", on="cif", n_boot=30, random_state=1
        )
    point = model.cif([2.0, 4.0], [0.0], "a")
    assert band.shape == (2, 2)
    assert np.all(band[:, 0] <= point + 1e-12)
    assert np.all(point <= band[:, 1] + 1e-12)


def test_issue_1602_interval_cox_refuses_covariates_of_another_width():
    # numpy's "operands could not be broadcast together" from sf, ff, df
    import surpyval as sp

    lo = np.arange(1.0, 13.0)
    Z = np.linspace(-1.0, 1.0, 12)[:, None] ** 2
    model = sp.CoxPH.fit(np.column_stack([lo, lo + 2.0]), Z, c=np.full(12, 2))
    with pytest.raises(ValueError, match="Z gives 2 per row"):
        model.sf([2.0, 4.0], [[0.1, 0.2], [0.3, 0.4]])


def _issue_1626_fit(censor_at=None):
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(60, 1))
    x = rng.weibull(1.5, 60) * 10
    left = np.floor(x)
    X = np.c_[left, left + 1]
    c = np.full(60, 2)
    if censor_at is not None:
        X[x > censor_at], c[x > censor_at] = censor_at, 1
    e = rng.integers(1, 3, 60)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CoxPH.fit(X, Z, c=c, e=e)


@pytest.mark.parametrize("event", [None, 1, 2])
def test_issue_1626_hf_is_zero_after_data_ending_in_failures(event):
    m = _issue_1626_fit()
    assert isinstance(m, CoxNPMLEModel)
    last = np.max(m.right)
    after = [np.nextafter(last, np.inf), last + 1, 100.0]
    np.testing.assert_array_equal(m.hf(after, [0.0], event), 0.0)
    np.testing.assert_array_equal(m.df(after, [0.0], event), 0.0)
    H = m.Hf([last, 100.0], [0.0], event)
    assert H[0] == H[1]
    if event is None:
        # The baseline survival falls to 0 at the last time: hf is inf
        # there, the jump of Hf.
        assert m.hf(last, [0.0]) == np.inf


@pytest.mark.parametrize("event", [None, 1, 2])
def test_issue_1626_hf_is_zero_after_a_last_censoring(event):
    # The last atom is (12, inf]: hf is 0 after 12, the last observed
    # time, where Hf is flat; at inf it is that atom's jump, as Hf(inf)
    # is inf.
    m = _issue_1626_fit(censor_at=12.0)
    assert np.isinf(np.max(m.right))
    H = m.Hf([11.0, 12.0], [0.0], event)
    assert m.hf(12.0, [0.0], event) == pytest.approx(H[1] - H[0])
    np.testing.assert_array_equal(m.hf([13.0, 1e3], [0.0], event), 0.0)
    np.testing.assert_array_equal(m.df([13.0, 1e3], [0.0], event), 0.0)
    np.testing.assert_array_equal(
        m.hf([13.0, 1e3], [[0.0], [1.0]], event, grid=True), 0.0
    )
    if event is None:
        assert m.hf(12.0, [0.0]) > 0
        assert m.Hf(np.inf, [0.0]) == np.inf
        assert m.hf(np.inf, [0.0]) == np.inf
    assert np.isnan(m.hf(np.nan, [0.0], event))


def test_issue_1626_hf_of_a_high_risk_row_is_finite_and_zero_after():
    # A row whose survival underflows to 0 before the last atom: hf was a
    # difference of -log S, inf - inf (nan), there and after the data.
    m = _issue_1626_fit()
    z = [600.0 / float(m.betas[0][0])]  # a risk of e^600, finite
    ends = np.sort(m.right)
    assert m.sf(ends[-2], z) == 0.0
    h = m.hf(ends[-3:], z)
    assert not np.isnan(h).any()
    np.testing.assert_array_equal(m.hf([ends[-1] + 1, 100.0], z), 0.0)


def test_curve_bounds_other_than_the_bootstrap_are_refused_with_the_reason():
    # No Wald variance of the NPMLE baseline exists in the literature this
    # fit follows (#1641 part d): the refusal says why and what to use
    x = [[0, 2], [1, 3], [2, 5], [4, 6], [3, 8], [5, 5], [7, 7], [1, 4]]
    c = [2, 2, 2, 2, 2, 0, 1, 2]
    model = sp.CoxPH.fit(x, [0, 0, 0, 0, 1, 1, 1, 1], c=c)
    with pytest.raises(ValueError, match=r"Huang 1996.*param_cb"):
        model.cb(4, [0], method="wald")
    with pytest.raises(ValueError, match=r"Banerjee 2007.*bootstrap"):
        model.cb(4, [0], method="lr")


def test_bootstrap_cb_past_the_refits_last_times_warns_only_its_own():
    # Right truncation gives an NPMLE fit whose curve is nan after its last
    # determined time tau; a refit's tau can fall before the fit's. Each
    # time's bound is read from the refits that define it, and numpy's
    # all-nan warnings stay inside.
    rng = np.random.default_rng(3)
    Z = rng.integers(0, 2, 40).astype(float)
    t = rng.weibull(1.5, 40) * 5 * np.exp(-0.5 * Z)
    tr = rng.uniform(4, 9, 40)
    keep = t < tr
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CoxPH.fit(t[keep], Z[keep], tr=tr[keep])
    x = np.array([1.0, 3.0, model.tau - 0.01, model.tau + 0.5])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.simplefilter("error", RuntimeWarning)
        out = model.cb(x, [0], n_boot=60, random_state=1)
    assert out.shape == (4, 2)
    assert np.all(np.isfinite(out[:3])) and np.all(np.isnan(out[3]))
    assert np.all(out[:3, 0] <= out[:3, 1])


# -- the curve's likelihood-ratio bound (#1641) ------------------------------


def _truncated_fit(seed=1, n=60, causes=False):
    """Exact times, right truncated at 6, one covariate: the data whose
    curve has a root-n NPMLE (the "root-n" regime)."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, 1))
    t = rng.weibull(1.5, n) * 5 * np.exp(-0.5 * Z[:, 0])
    keep = t <= 6
    t, Z = np.round(t[keep], 2), Z[keep]
    kw = {}
    if causes:
        kw["e"] = np.where(rng.uniform(size=t.size) < 0.5, "a", "b")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CoxPH.fit(t, Z, tr=np.full(t.size, 6.0), **kw)


@pytest.mark.parametrize("interval", [False, True])
def test_maximise_on_curve_is_the_constrained_maximum(interval):
    # The constrained NPMLE against scipy's SLSQP over the same
    # likelihood with the same equality and d >= 0, on a right-truncated
    # fit and on an interval-censored one, below and above the estimate
    from scipy.optimize import minimize

    from surpyval.univariate.regression.proportional_hazards import (
        _cs_npmle as engine,
    )
    from surpyval.univariate.regression.proportional_hazards.cox_npmle import (
        _Fit,
    )

    if interval:
        rng = np.random.default_rng(1)
        Z = rng.normal(size=(25, 1))
        t = rng.weibull(1.5, 25) * 5 * np.exp(-0.5 * Z[:, 0])
        x = np.c_[np.floor(t), np.floor(t) + 1]
        model = CoxPH.fit(x, Z, c=np.full(25, 2))
    else:
        model = _truncated_fit(n=25)
    rows = model._fit_data
    fit = _Fit(rows, 1, np.array([0]), 1e-12)
    z0 = np.array([0.7])
    lik = engine.Likelihood(fit.s, rows.Z - z0)
    d = fit.d * np.exp(fit.beta @ (z0 - fit.mean))[:, None]
    theta = lik.join(fit.beta, d)
    assert lik.value(theta) == pytest.approx(fit.solution.value, abs=1e-12)
    t0 = float(np.median(fit.s.right[np.isfinite(fit.s.right)]))
    mask = engine.curve_mask(lik, t0, None)
    H = d[mask].sum()
    np.testing.assert_allclose(H, model.Hf(t0, z0), rtol=1e-12)
    nb = lik.n_beta
    c = np.zeros(theta.size)
    c[nb:] = mask[lik.free]
    for a in (0.5 * H, 1.5 * H, 3.0 * H):
        ours = engine.maximise_on_curve(lik, theta, mask, a)
        assert ours.converged
        np.testing.assert_allclose(c @ ours.theta, a, rtol=1e-12)
        start = theta.copy()
        start[c > 0] *= a / H
        ref = minimize(
            lambda v: -lik.value(v) if np.all(v[nb:] >= 0) else 1e10,
            start,
            jac=lambda v: -lik.derivatives(v).grad,
            method="SLSQP",
            bounds=[(None, None)] * nb + [(0, None)] * (theta.size - nb),
            constraints=[
                {"type": "eq", "fun": lambda v: c @ v - a, "jac": lambda v: c}
            ],
            options={"ftol": 1e-14, "maxiter": 2000},
        )
        assert ref.success
        assert ours.value == pytest.approx(-ref.fun, abs=1e-10)
        # the multiplier is the derivative of the constrained maximum
        h = 1e-5 * a
        up = engine.maximise_on_curve(lik, ours.theta, mask, a + h).value
        down = engine.maximise_on_curve(lik, ours.theta, mask, a - h).value
        assert ours.multiplier == pytest.approx(
            (up - down) / (2 * h), rel=1e-4, abs=1e-6
        )


def test_maximise_on_curve_refuses_what_cannot_be_held():
    from surpyval.univariate.regression.proportional_hazards import (
        _cs_npmle as engine,
    )

    model = _truncated_fit(n=25)
    rows = model._fit_data
    s = engine.build(rows.xl, rows.xr, rows.cause, rows.n, rows.tl, rows.tr, 1)
    lik = engine.Likelihood(s, rows.Z)
    theta = lik.start()
    before = engine.curve_mask(lik, -1.0, None)
    assert not before.any()
    with pytest.raises(ValueError, match="cannot be held"):
        engine.maximise_on_curve(lik, theta, before, 0.5)
    mask = engine.curve_mask(lik, 3.0, None)
    for bad in (-1.0, np.inf, np.nan):
        with pytest.raises(ValueError, match="cannot be held"):
            engine.maximise_on_curve(lik, theta, mask, bad)
    # held at 0: every increment up to 3 is 0 (and the likelihood -inf,
    # as rows failed by then have no mass to fail on)
    with np.errstate(all="ignore"):
        zero = engine.maximise_on_curve(lik, theta, mask, 0.0)
    assert np.all(lik.split(zero.theta)[1][mask] == 0.0)


def _lr(model, x, Z, on="sf", alpha_ci=0.05, bound="two-sided", event=None):
    """The chi-square profile likelihood-ratio bound, kept as an internal
    while ``cb(method="lr")`` refuses it for want of a verified limit
    theorem with covariates (#1641)."""
    return model._cb_lr(x, Z, event, on, alpha_ci, bound)


def test_curve_lr_bound_is_thomas_and_grunkemeier_without_covariates():
    # With a covariate of zeros (aliased) and a truncation time past every
    # time (no truncation term), the fit is the Kaplan-Meier estimate and
    # the profile likelihood ratio of S(t) is Thomas and Grunkemeier's
    # (1975), KaplanMeier.cb(method="lr"): an independent closed form, and
    # the one case where the bound is offered (its limit is proved)
    rng = np.random.default_rng(3)
    t = np.round(rng.weibull(1.3, 40) * 5, 1)
    cens = np.round(rng.uniform(2, 9, 40), 1)
    x, c = np.minimum(t, cens), (t > cens).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CoxPH.fit(x, np.zeros((40, 1)), c=c, tr=np.full(40, 1e6))
    km = sp.KaplanMeier.fit(x, c=c)
    # within the data, the tail and the last failure and last time too
    # (past the last time KaplanMeier gives nan, this model holds its sf)
    tq = np.r_[1.0, 3.0, 5.0, x[c == 0].max(), x.max()]
    # (the NPMLE is solved to its tolerance on the likelihood: 1e-8 here)
    np.testing.assert_allclose(model.sf(tq, [0.0]), km.sf(tq), rtol=1e-7)
    for alpha, bound in ((0.05, "two-sided"), (0.1, "lower"), (0.2, "upper")):
        np.testing.assert_allclose(
            model.cb(tq, [0.0], method="lr", alpha_ci=alpha, bound=bound),
            km.cb(tq, method="lr", alpha_ci=alpha, bound=bound),
            rtol=1e-6,
        )


def test_curve_lr_bound_is_where_the_profile_deviance_reaches_chi2():
    from scipy.stats import chi2, norm

    model = _truncated_fit()
    z0 = np.array([0.3])
    H, profile = model._curve_profile(2.5, z0, None)
    top = profile(H)
    two = _lr(model, 2.5, z0, on="Hf")
    for b in two:
        assert 2 * (top - profile(b)) == pytest.approx(
            chi2.ppf(0.95, 1), abs=1e-6
        )
    upper = _lr(model, 2.5, z0, on="Hf", bound="upper")
    assert 2 * (top - profile(upper)) == pytest.approx(
        norm.ppf(0.95) ** 2, abs=1e-6
    )
    # the scales: sf falls as Lambda rises, ff = 1 - sf
    sf = _lr(model, 2.5, z0)
    np.testing.assert_allclose(sf, np.exp(-two[::-1]), rtol=1e-12)
    ff = _lr(model, 2.5, z0, on="ff")
    np.testing.assert_allclose(ff, 1 - sf[::-1], rtol=1e-12)
    np.testing.assert_allclose(
        _lr(model, 2.5, z0, bound="lower"),
        np.exp(-upper),
        rtol=1e-12,
    )
    assert sf[0] < model.sf(2.5, z0) < sf[1]


def test_curve_lr_bound_with_causes():
    # Each cause's cumulative hazard (event=), and the all-cause survival,
    # whose constraint holds both causes' increments
    model = _truncated_fit(causes=True)
    z0 = np.array([0.3])
    for event in ("a", "b"):
        H = model.Hf(2.5, z0, event)
        bounds = _lr(model, 2.5, z0, event=event, on="Hf")
        assert bounds[0] < H < bounds[1]
    sf = _lr(model, 2.5, z0)
    assert sf[0] < model.sf(2.5, z0) < sf[1]
    with pytest.raises(ValueError, match="not linear.*bootstrap"):
        _lr(model, 2.5, z0, on="cif", event="a")


def test_curve_lr_bound_edges():
    model = _truncated_fit()
    z0 = [0.3]
    # before the first atom every fit has sf 1; nan in, nan out
    np.testing.assert_array_equal(_lr(model, 0.0, z0), [1.0, 1.0])
    assert np.isnan(_lr(model, np.nan, z0)).all()
    out = _lr(model, [0.0, 2.5, np.nan], z0)
    assert out.shape == (3, 2)
    assert np.isnan(out[2]).all() and np.all(out[0] == 1.0)


def test_curve_lr_refusals_say_why_and_what_to_use():
    rng = np.random.default_rng(2)
    Z = rng.normal(size=(40, 1))
    t = rng.weibull(1.5, 40) * 5
    # case-2 interval censoring
    x = np.c_[np.floor(t), np.floor(t) + 1]
    model = CoxPH.fit(x, Z, c=np.full(40, 2))
    with pytest.raises(ValueError, match=r"no limit .* published.*bootstrap"):
        model.cb(2.0, [0.0], method="lr")
    # current status: each unit inspected once, failed before or not
    C = rng.uniform(1, 8, 40)
    xc = np.where(t <= C, C, C)
    cs = np.where(t <= C, -1, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        current = CoxPH.fit(xc, Z, c=cs)
    with pytest.raises(ValueError, match=r"Banerjee 2007.*bootstrap"):
        current.cb(2.0, [0.0], method="lr")
    # exact and right-censored rows with covariates, or with a truncation
    # term: chi-square is proved for the Kaplan-Meier estimate only
    with pytest.raises(ValueError, match=r"Thomas and Grunkemeier.*bootstrap"):
        _truncated_fit().cb(2.0, [0.0], method="lr")
    # (no covariates, but each row's own right truncation time, a term in
    # the likelihood; a common one leaves none, and is the proved case)
    rng = np.random.default_rng(500)
    life, cens = rng.weibull(1.2, 50) * 4, rng.uniform(0.5, 12, 50)
    tr = np.round(rng.uniform(4, 9, 50), 1)
    x, c = np.minimum(life, cens), (life > cens).astype(int)
    seen = x < tr
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        no_covariates = CoxPH.fit(
            np.round(x[seen], 1),
            np.zeros((int(seen.sum()), 1)),
            c=c[seen],
            tr=tr[seen],
        )
    assert np.all(np.isnan(no_covariates.betas))
    assert no_covariates._curve_lr_regime() == "root-n"
    with pytest.raises(ValueError, match=r"Thomas and Grunkemeier.*bootstrap"):
        no_covariates.cb(2.0, [0.0], method="lr")
    # a restored model has no rows to profile
    restored = type(_truncated_fit()).from_dict(_truncated_fit().to_dict())
    with pytest.raises(ValueError, match="restored from a dict"):
        restored.cb(2.0, [0.0], method="lr")


@pytest.mark.parametrize("causes", [False, True])
def test_maximise_on_curve_returns_a_kkt_point_on_truncated_data(causes):
    # The review's hard design: right-censored rows, each its own right
    # truncation time, held from 0.05 to 8 times the estimate. Where it
    # converges, the answer is a Karush-Kuhn-Tucker point (the gradient,
    # less the multiplier on the masked increments, is 0 on the positive
    # increments and the coefficients, at most 0 on those at 0), and
    # SLSQP started there gains nothing once its constraint's slack is
    # counted (the likelihood is not concave with truncation, so it is
    # a local maximum, as the solver's docstring says)
    from scipy.optimize import minimize

    from surpyval.univariate.regression.proportional_hazards import (
        _cs_npmle as engine,
    )

    rng = np.random.default_rng(501)
    Z = rng.normal(size=(50, 1))
    life = rng.weibull(1.2, 50) * 4 * np.exp(-0.6 * Z[:, 0])
    cens = rng.uniform(0.5, 12, 50)
    x, c = np.minimum(life, cens), (life > cens).astype(int)
    tr = np.round(rng.uniform(4, 9, 50), 1)
    seen = x < tr
    x, c, Z, tr = np.round(x[seen], 1), c[seen], Z[seen], tr[seen]
    # (a time rounded onto its truncation time is taken as a failure there)
    c[x >= tr] = 0
    x = np.minimum(x, tr)
    kw = {}
    if causes:
        kw["e"] = np.where(rng.uniform(size=x.size) < 0.5, "a", "b")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CoxPH.fit(x, Z, c=c, tr=tr, **kw)
    z0 = np.array([0.3])
    solved = 0
    for t0 in np.quantile(x, [0.2, 0.5, 0.8]):
        H, _ = model._curve_profile(float(t0), z0, None)
        fit = model._lr_fit
        lik = engine.Likelihood(fit.s, model._fit_data.Z - z0)
        d = fit.d * np.exp(fit.beta @ (z0 - fit.mean))[:, None]
        if fit.s.ref >= 0:
            d[:, -1] /= d[fit.s.ref, -1]
        theta = lik.join(fit.beta, d)
        mask = engine.curve_mask(lik, float(t0), None)
        nb = lik.n_beta
        cvec = np.zeros(theta.size)
        cvec[nb:] = mask[lik.free]
        for f in (0.05, 0.5, 2.0, 8.0):
            a = f * H
            with np.errstate(all="ignore"):
                sol = engine.maximise_on_curve(lik, theta, mask, a)
            if not sol.converged:
                continue
            solved += 1
            r = lik.derivatives(sol.theta).grad - sol.multiplier * cvec
            dpos = sol.theta[nb:] > 0
            scale = 1e-4 * max(1.0, abs(sol.multiplier))
            assert np.all(np.abs(r[:nb]) < scale)
            assert np.all(np.abs(r[nb:][dpos]) < scale)
            assert np.all(r[nb:][~dpos] < scale)
            ref = minimize(
                lambda v: -lik.value(v) if np.all(v[nb:] >= 0) else 1e10,
                sol.theta,
                jac=lambda v: -lik.derivatives(v).grad,
                method="SLSQP",
                bounds=[(None, None)] * nb + [(0, None)] * (theta.size - nb),
                constraints=[
                    {
                        "type": "eq",
                        "fun": lambda v: cvec @ v - a,
                        "jac": lambda v: cvec,
                    }
                ],
                options={"ftol": 1e-15, "maxiter": 2000},
            )
            slack = sol.multiplier * (cvec @ ref.x - a)
            assert -ref.fun - slack <= sol.value + 1e-6
    # (most solve: a non-converged one is nan to the bound, not a value)
    assert solved >= 10


# -- one time with several covariate rows (#1989) -------------------------

_ROWS = np.array([[0.0, -0.8], [1.0, -0.5], [0.0, 0.0]])


def _issue_1989_fit(which):
    rng = np.random.default_rng(0)
    Z = np.column_stack([np.arange(40) % 2, np.linspace(-1, 1, 40)])
    t = rng.weibull(1.5, 40) * 10 * np.exp(-0.5 * Z[:, 0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        if which == "right-truncated":
            return CoxPH.fit(x=t, Z=Z, tr=t + 5.0)
        x = np.column_stack([np.floor(t), np.floor(t) + 1])
        e = None
        if which == "causes":
            e = np.where(np.arange(40) % 3 == 0, "a", "b")
        return CoxPH.fit(x=x, c=np.full(40, 2), Z=Z, e=e)


def _issue_1989_same(f, x=4.0, rows=_ROWS):
    """``f`` at one time, given in each way, is ``f`` at the time repeated
    once per row, bit for bit, and tells the rows apart."""
    want = f([x] * len(rows), rows)
    assert want.shape[0] == len(rows)
    assert not np.array_equal(want[0], want[1])
    for one in (x, [x], [[x]]):
        got = f(one, rows)
        assert got.shape == want.shape
        np.testing.assert_array_equal(got, want)
    # one row at one time keeps the time's shape
    np.testing.assert_array_equal(f(x, rows[1]), want[1])
    assert f(x, rows[1]).shape == want[1].shape
    assert f([x], rows[1]).shape == (1,) + want[1].shape


@pytest.mark.parametrize(
    "which, event, fname",
    [
        (which, event, fname)
        for which, event in (
            ("right-truncated", None),
            ("interval", None),
            ("causes", None),
            ("causes", "a"),
            ("causes", "b"),
        )
        for fname in ("sf", "ff", "Hf", "hf", "df", "cif")
        # (cif of a fit with causes names its cause)
        if (which, event, fname) != ("causes", None, "cif")
    ],
)
def test_issue_1989_one_time_gives_one_value_per_row(which, event, fname):
    model = _issue_1989_fit(which)
    f = getattr(model, fname)
    # (the first time the curve steps, so that hf and df are not 0)
    x = float(model.x[model.hf(model.x, _ROWS[0], event) > 0][0])
    _issue_1989_same(lambda x, Z: f(x, Z, event), x)


@pytest.mark.parametrize("bound", ["two-sided", "lower", "upper"])
@pytest.mark.parametrize(
    "which, event, on",
    [
        (which, None, on)
        for which in ("right-truncated", "interval")
        for on in ("sf", "ff", "Hf", "cif")
    ]
    + [("causes", None, "sf")]
    + [("causes", "a", on) for on in ("sf", "ff", "Hf", "cif")],
)
def test_issue_1989_one_time_gives_one_bound_per_row(which, event, on, bound):
    model = _issue_1989_fit(which)

    def cb(x, Z):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return model.cb(
                x, Z, event, on=on, bound=bound, n_boot=6, random_state=1
            )

    _issue_1989_same(cb)


@pytest.mark.parametrize("method", ["wald", "lr"])
@pytest.mark.parametrize("bound", ["two-sided", "lower"])
def test_issue_1989_wald_and_lr_bounds_of_one_time(method, bound):
    """Offered where no coefficient is estimated, so the rows' bounds are
    alike; each has one."""
    t = np.array([1.0, 2.0, 3.5, 4.0, 5.5, 7.0, 8.0, 9.0])
    tr = t + 5.0 if method == "wald" else np.full(8, 20.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model = CoxPH.fit(x=t, Z=np.zeros((8, 1)), tr=tr)
    rows = np.zeros((3, 1))
    want = model.cb([4.0] * 3, rows, method=method, bound=bound)
    assert want.shape == ((3, 2) if bound == "two-sided" else (3,))
    assert np.all(np.isfinite(want))
    for one in (4.0, [4.0], [[4.0]]):
        got = model.cb(one, rows, method=method, bound=bound)
        np.testing.assert_array_equal(got, want, strict=True)


@pytest.mark.parametrize("which", ["right-truncated", "interval", "causes"])
@pytest.mark.parametrize("times, k", [([2.0, 4.0], 3), ([2.0, 4.0, 6.0], 2)])
def test_issue_1989_rows_that_do_not_pair_are_refused(which, times, k):
    """With ``IntervalCoxPH``'s messages, by every function and by ``cb``,
    which takes no ``grid`` and so does not name it."""
    model = _issue_1989_fit(which)
    x = [[0, 2], [1, 3], [2, 5], [4, 6], [3, 8], [5, 5]]
    Z = [[0, 1], [1, 0], [0, 0], [1, 1], [0, 2], [1, 2]]
    other = IntervalCoxPH.fit(x, Z, c=[2, 2, 2, 2, 2, 0])
    rows = _ROWS[:k]
    event = "a" if which == "causes" else None

    def refusal(f, *args, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with pytest.raises(ValueError) as got:
                f(times, rows, *args, **kwargs)
        return str(got.value)

    of_a_function, of_cb = refusal(other.sf), refusal(other.cb)
    assert "pass grid=True" in of_a_function
    assert "grid" not in of_cb
    for name in ("sf", "ff", "Hf", "hf", "df", "cif"):
        assert refusal(getattr(model, name), event) == of_a_function
    for on in ("sf", "ff", "Hf", "cif"):
        got = refusal(model.cb, event, on=on, n_boot=6, random_state=1)
        assert got == of_cb


# -- what the partial-likelihood fit's model has too ------------------------


def _one_covariate():
    rng = np.random.default_rng(8)
    Z = rng.normal(size=(50, 1)).round(2)
    t = 6 * rng.weibull(1.4, 50) * np.exp(-0.4 * Z[:, 0])
    left = np.floor(t)
    return np.column_stack([left, left + 1]), Z, np.full(50, 2)


@pytest.mark.parametrize("fitter", [CoxPH, IntervalCoxPH])
def test_the_global_test_is_the_profile_likelihoods(fitter):
    x, Z, c = _one_covariate()
    model = fitter.fit(x, Z, c=c)
    test = model.likelihood_ratio_test()
    assert test["df"] == 1
    # The bound at the level of the test's p value is at no effect
    at = model.param_cb("coef_0", alpha_ci=test["p_value"], method="lr")
    assert np.min(np.abs(at)) == pytest.approx(0, abs=1e-4)
    # ... and with no effect the chance of each unit's interval, one of
    # those between looks 1 apart, is the share of the units in it
    shares = np.unique(x[:, 0], return_counts=True)[1] / 50
    null = 50 * np.sum(shares * np.log(shares))
    assert test["log_likelihood_null"] == pytest.approx(null, abs=1e-6)
    again = type(model).from_dict(model.to_dict())
    with pytest.raises(ValueError, match="does not (keep|carry)"):
        again.likelihood_ratio_test()


def test_the_global_test_with_causes_counts_every_coefficient():
    x, Z, c = _one_covariate()
    e = np.where(np.arange(50) % 3 == 0, "crack", "wear")
    model = CoxPH.fit(x, np.column_stack([Z, Z[::-1]]), c=c, e=e)
    test = model.likelihood_ratio_test()
    assert test["df"] == 4
    assert test["log_likelihood"] == model.log_likelihood
    assert 0 < test["p_value"] < 1


def test_the_life_of_one_unit_and_what_is_left_of_it():
    x, Z, c = _one_covariate()
    model = CoxPH.fit(x, Z, c=c)
    life = model.at(Z[3])
    t = [1.0, 3.5, 6.0]
    np.testing.assert_array_equal(life.sf(t), model.sf(t, Z[3]))
    how = dict(method="bootstrap", n_boot=20, random_state=1)
    np.testing.assert_array_equal(life.cb(t, **how), model.cb(t, Z[3], **how))
    left = model.cs(2.0, 3.0, Z[3])
    assert left == pytest.approx(model.sf(5.0, Z[3]) / model.sf(3.0, Z[3]))
    # With causes, two columns and one row: the event-free life, and one
    # cause's own hazard
    e = np.where(np.arange(50) % 3 == 0, "crack", "wear")
    causes = CoxPH.fit(x, np.column_stack([Z, Z[::-1]]), c=c, e=e)
    row = [0.2, -0.1]
    assert causes.at(row).sf(4.0) == causes.sf(4.0, row)
    own = np.diff(causes.Hf([3.0, 5.0], row, event="wear"))[0]
    got = causes.cs(2.0, 3.0, row, event="wear")
    assert got == pytest.approx(np.exp(-own))


def test_concordance_where_the_order_of_failure_is_known():
    x, Z, c = _one_covariate()
    model = CoxPH.fit(x, Z, c=c)
    with pytest.raises(ValueError, match="left- or interval-censored"):
        model.concordance()
    times, flags = x[:, 1] + np.arange(50) / 100, np.arange(50) % 5 == 0
    got = model.concordance(times, flags, Z)
    want = sp.metrics.concordance_index(times, flags, Z[:, 0] * model.beta[0])
    assert float(got) == float(want)
    # Exact lives, in the data because they ended by 12
    exact = x[:, 1] + np.arange(50) / 100
    seen = exact < 12
    with pytest.warns(UserWarning):
        kept = CoxPH.fit(exact[seen], Z[seen], tr=np.full(seen.sum(), 12.0))
    assert kept.estimator == NPMLE
    assert 0.5 < kept.concordance() < 1
    # One risk per cause ranks no unit
    e = np.where(np.arange(50) % 3 == 0, "crack", "wear")
    causes = CoxPH.fit(x, Z, c=c, e=e)
    with pytest.raises(ValueError, match="one cause at a time"):
        causes.concordance(times, flags, Z)
    risk = causes.phi(Z, event="wear")
    assert 0 < sp.metrics.concordance_index(times, e != "wear", risk) < 1
