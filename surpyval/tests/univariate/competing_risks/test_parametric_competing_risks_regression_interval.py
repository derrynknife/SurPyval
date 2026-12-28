"""``ParametricCompetingRisksRegression`` on left- and interval-censored
rows: the joint fit. Checked against the likelihood integrated row by row
with ``scipy.integrate.quad`` from the closed-form cumulative hazards, the
closed form of exponential causes, and the fits it reduces to: without
covariates (``ParametricCompetingRisks``), with one cause (the regression
itself), with windows shrinking to a point (the exact-time fit), and with
no window at all (the fit a cause at a time)."""

import json
import math
from dataclasses import replace

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest
from scipy.integrate import quad

from surpyval import (
    AcceleratedLife,
    ExponentialPH,
    LogNormalAFT,
    ParametricCompetingRisks,
    ParametricCompetingRisksRegression,
    Weibull,
    WeibullAFT,
    WeibullPH,
    WeibullPO,
    life_models,
)
from surpyval.univariate.competing_risks.parametric import (
    _interval_likelihood as without,
)
from surpyval.univariate.competing_risks.regression import (
    _interval_likelihood as joint,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway

Fit = ParametricCompetingRisksRegression.fit


TRUE = {"a": (10.0, 2.0, 0.8, -0.4), "b": (18.0, 1.2, -0.5, 0.3)}


def draw(n, seed, end=12.0):
    """Two Weibull proportional hazards causes and two covariates."""
    rng = np.random.default_rng(seed)
    Z = np.column_stack([rng.binomial(1, 0.5, n), rng.normal(size=n)])
    times = [
        alpha * (rng.exponential(size=n) / np.exp(Z @ [g0, g1])) ** (1 / beta)
        for alpha, beta, g0, g1 in TRUE.values()
    ]
    T = np.minimum(*times)
    e = np.where(times[0] < times[1], "a", "b").astype(object)
    e[T > end] = None
    return rng, np.minimum(T, end), Z, e


def windows(x, e, gap):
    """The inspection window, ``gap`` wide, of every failure."""
    hi = gap * np.ceil(x / gap)
    found = np.array([v is not None for v in e])
    X = np.column_stack([np.where(found, hi - gap, x), np.where(found, hi, x)])
    return X, np.where(found, 2, 1)


def mixed_rows(n=120, seed=7):
    """Rows of every kind: exact, right, left and interval censored, with
    and without a cause, and entry times."""
    rng, x, Z, e = draw(n, seed)
    X, c = windows(x, e, 2.5)
    kind = rng.integers(0, 4, n)
    exact = (c == 2) & (kind == 0)
    X[exact] = x[exact, None]
    c[exact] = 0
    left = (c == 2) & (kind == 1)
    X[left, 0] = X[left, 1]
    c[left] = -1
    nameless = np.isin(c, (-1, 2)) & (rng.random(n) < 0.2)
    e[nameless] = None
    lower = np.where(c == -1, 0.0, X[:, 0])
    tl = np.where(rng.random(n) < 0.5, 0.0, 0.6 * lower)
    late = left & (rng.random(n) < 0.5)
    tl[late] = 0.5 * X[late, 1]
    count = rng.integers(1, 4, n)
    return X, Z, e, c, count, tl


def brute(theta, X, Z, e, c, n, tl):
    """The negative log-likelihood, a row at a time, each window's
    integral by adaptive quadrature: over the age, and in a window from 0
    over the log of the cause's own cumulative hazard, as the integrand is
    all but infinite at an age of 0 where a shape is small."""
    a, b = np.split(np.asarray(theta, dtype=float), 2)
    par = {"a": a, "b": b}

    def H(k, u, z):
        alpha, beta, g0, g1 = par[k]
        return (u / alpha) ** beta * math.exp(g0 * z[0] + g1 * z[1])

    def h(k, u, z):
        return par[k][1] / u * H(k, u, z)

    def S(u, z):
        return math.exp(-H("a", u, z) - H("b", u, z))

    def from_zero(k, hi, z):
        other = "b" if k == "a" else "a"
        alpha, beta, _, _ = par[k]
        gamma, delta, _, _ = par[other]
        at_1, other_at_1 = H(k, alpha, z), H(other, gamma, z)

        def failing(v):
            log_age = math.log(alpha) + (v - math.log(at_1)) / beta
            beside = math.exp(delta * (log_age - math.log(gamma)))
            return math.exp(v - math.exp(v) - other_at_1 * beside)

        top = math.log(H(k, hi, z))
        ends = [top - 50.0, top - 10.0, top - 3.0, top]
        return sum(
            quad(failing, a, b, epsabs=0, epsrel=1e-11, limit=200)[0]
            for a, b in zip(ends[:-1], ends[1:])
        )

    total = 0.0
    for (lo, hi), z, k, flag, m, entry in zip(X, Z, e, c, n, tl):
        lo = entry if flag == -1 else lo
        if flag == 1:
            p = S(lo, z)
        elif flag == 0:
            p = h(k, lo, z) * S(lo, z)
        elif k is None:
            p = S(lo, z) - S(hi, z)
        elif lo == 0:
            p = from_zero(k, hi, z)
        else:
            p = quad(
                lambda u: h(k, u, z) * S(u, z),
                lo,
                hi,
                epsabs=0,
                epsrel=1e-11,
                limit=200,
            )[0]
        total -= m * math.log(p / S(entry, z))
    return total


def joint_neg_ll(model, theta):
    """The model's own joint likelihood, at any parameters."""
    data = model._joint_likelihood._recentred([None] * len(model.causes))
    return float(data.neg_ll(data.split(np.asarray(theta, dtype=float))))


@pytest.fixture(scope="module")
def mixed():
    data = mixed_rows()
    X, Z, e, c, n, tl = data
    return data, Fit(X, Z, e, c=c, n=n, tl=tl)


@pytest.fixture(scope="module")
def inspected():
    _, x, Z, e = draw(150, 21)
    X, c = windows(x, e, 3.0)
    return (X, Z, e, c), Fit(X, Z, e, c=c)


# -- the likelihood --------------------------------------------------------


def test_the_likelihood_is_the_integrated_one(mixed):
    data, model = mixed
    assert model.maximum == "not proven"
    kinds = {(int(c), k is None) for c, k in zip(data[3], data[2])}
    assert kinds == {
        (0, False),
        (1, True),
        (-1, False),
        (-1, True),
        (2, False),
        (2, True),
    }
    npt.assert_allclose(model.neg_ll(), brute(model.params, *data), rtol=1e-9)


def test_the_nodes_hold_away_from_the_estimate(mixed):
    # The likelihood-ratio bounds read the likelihood there, with the
    # nodes set at the estimate.
    data, model = mixed
    rng = np.random.default_rng(3)
    se = model.standard_errors()
    for _ in range(4):
        theta = model.params + 2.0 * se * rng.uniform(-1, 1, se.size)
        npt.assert_allclose(
            joint_neg_ll(model, theta), brute(theta, *data), rtol=1e-7
        )


def test_the_estimate_is_the_maximum_and_the_covariance_its_curvature(mixed):
    data, model = mixed
    params, se = model.params, model.standard_errors()
    h = 0.01
    step = h * se
    p = params.size

    def at(d):
        return brute(params + d * step, *data)

    eye = np.eye(p)
    up = np.array([at(eye[i]) for i in range(p)])
    down = np.array([at(-eye[i]) for i in range(p)])
    # the gradient, in standard errors
    npt.assert_allclose((up - down) / (2 * h), 0.0, atol=2e-3)
    hess = np.empty((p, p))
    for i in range(p):
        for j in range(i, p):
            corners = [
                at(s * eye[i] + t * eye[j]) * s * t
                for s in (1, -1)
                for t in (1, -1)
            ]
            hess[i, j] = hess[j, i] = sum(corners) / (4 * h**2)
    npt.assert_allclose(
        model.covariance() / np.outer(se, se), np.linalg.inv(hess), atol=1e-3
    )


@pytest.mark.parametrize("seed", [23, 24])
def test_the_nodes_are_set_again_where_the_search_moved_far(seed):
    # Every failure of cause "b" was found at the first inspection, so its
    # law spreads out without end. The search went on to a scale of 1e24
    # with the nodes set at 1e5, where the likelihood it saw was 0.007 to
    # 0.009 off, and the fit was said to have passed the checks.
    _, x, Z, e = draw(40, seed)
    X, c = windows(x, e, 6.0)
    assert set(X[e == "b", 1]) == {6.0}
    with pytest.warns(UserWarning, match="did not reach|No finite maximum"):
        model = Fit(X, Z, e, c=c)
    assert model.maximum not in ("verified", "not proven")
    own = brute(model.params, X, Z, e, c, np.ones(40), np.zeros(40))
    assert model.neg_ll() == pytest.approx(own, abs=1e-6)


def test_exponential_causes_have_a_closed_form():
    # With constant hazards r_k = exp(g_k z) / alpha_k and R their sum, a
    # window's probability is r_k / R * (exp(-R a) - exp(-R b)).
    _, x, Z, e = draw(80, 5)
    X, c = windows(x, e, 4.0)
    Z = Z[:, :1]
    model = Fit(X, Z, e, c=c, model=ExponentialPH)

    def neg_ll(theta):
        rate_a = theta[0] * np.exp(theta[1] * Z[:, 0])
        rate_b = theta[2] * np.exp(theta[3] * Z[:, 0])
        R = rate_a + rate_b
        own = np.where(e == "a", rate_a, rate_b)
        lo, hi = X.T
        p = np.where(
            c == 2, own / R * (np.exp(-R * lo) - np.exp(-R * hi)), 1.0
        )
        return -np.sum(np.where(c == 2, np.log(p), -R * lo))

    npt.assert_allclose(model.neg_ll(), neg_ll(model.params), rtol=1e-12)
    other = model.params * [1.2, 0.7, 0.8, 1.5]
    npt.assert_allclose(joint_neg_ll(model, other), neg_ll(other), rtol=1e-9)
    rates = np.exp(model.params[[1, 3]]) * model.params[[0, 2]]
    npt.assert_allclose(
        model.cif(6.0, [[1.0]], "a"),
        rates[0] / rates.sum() * -np.expm1(-6 * rates.sum()),
        rtol=1e-9,
    )


# -- what it reduces to ----------------------------------------------------


def test_no_covariate_effect_is_the_fit_without_covariates(mixed):
    (X, Z, e, c, n, tl), _ = mixed
    plain = ParametricCompetingRisks.fit(X, e, c=c, n=n, tl=tl)
    for column in (0.0, 3.0):
        with pytest.warns(UserWarning, match="cannot be estimated"):
            model = Fit(X, np.full((len(e), 1), column), e, c=c, n=n, tl=tl)
        est = [0, 1, 3, 4]
        npt.assert_allclose(model.params[est], plain.params, rtol=1e-4)
        assert np.isnan(model.params[[2, 5]]).all()
        npt.assert_allclose(model.neg_ll(), plain.neg_ll(), rtol=1e-9)
        npt.assert_allclose(model.aic(), plain.aic(), rtol=1e-9)
        npt.assert_allclose(model.bic(), plain.bic(), rtol=1e-9)
        cov = model.covariance()
        npt.assert_allclose(
            cov[np.ix_(est, est)], plain.covariance(), rtol=1e-3
        )
        assert np.isnan(cov[2]).all() and np.isnan(cov[:, 5]).all()
        t = np.array([3.0, 8.0])
        npt.assert_allclose(
            model.cif(t, [[column]] * 2, "a"), plain.cif(t, "a"), rtol=1e-4
        )
        npt.assert_allclose(
            model.cb(t, [[column]] * 2, event="a"),
            plain.cb(t, event="a"),
            rtol=1e-3,
        )


def test_one_cause_is_the_regression_itself():
    _, x, Z, e = draw(100, 11)
    X, c = windows(x, e, 3.0)
    e = np.where(c == 2, "only", None)
    model = Fit(X, Z, e, c=c)
    alone = WeibullPH.fit(X, Z, c=c)
    npt.assert_allclose(model.params, alone.params, rtol=1e-4)
    npt.assert_allclose(model.neg_ll(), alone.neg_ll(), rtol=1e-10)
    se = np.sqrt(np.diag(alone.covariance()))
    npt.assert_allclose(
        model.covariance() / np.outer(se, se),
        alone.covariance() / np.outer(se, se),
        atol=1e-3,
    )
    t, rows = [2.0, 7.0], [[1.0, 0.5], [0.0, -1.0]]
    for method in ("wald", "lr"):
        npt.assert_allclose(
            model.cb(t, rows, on="sf", method=method),
            alone.cb(t, rows, on="sf", method=method),
            rtol=1e-3,
        )


def test_short_windows_tend_to_the_exact_fit():
    _, x, Z, e = draw(120, 13)
    found = np.array([v is not None for v in e])
    exact = Fit(x, Z, e)
    se = exact.standard_errors()
    gaps = []
    for h in (1e-2, 1e-4, 1e-7):
        X = np.column_stack([x - h * found, x + h * found])
        model = Fit(X, Z, e, c=np.where(found, 2, 1))
        gaps.append(np.max(np.abs(model.params - exact.params) / se))
        npt.assert_allclose(model.standard_errors(), se, rtol=10 * h + 1e-4)
        # the density times the window
        npt.assert_allclose(
            model.neg_ll() + found.sum() * np.log(2 * h),
            exact.neg_ll(),
            rtol=h + 1e-6,
        )
    assert gaps[0] < 1e-2 and gaps[1] < 1e-4 and gaps[2] < 1e-4


def test_rows_without_windows_are_fitted_as_before():
    _, x, Z, e = draw(100, 17)
    model = Fit(x, Z, e)
    assert model._joint is None and "joint" not in model.to_dict()
    assert model.to_dict()["schema"] < 8
    found = np.array([v is not None for v in e])
    for k in ("a", "b"):
        c = np.where(found & (e == k), 0, 1)
        alone = WeibullPH.fit(x, Z, c=c)
        npt.assert_array_equal(model.models[k].params, alone.params)
        npt.assert_array_equal(
            model.models[k].covariance(), alone.covariance()
        )


def test_the_causes_are_correlated_and_each_model_has_its_block(inspected):
    _, model = inspected
    cov = model.covariance()
    between = cov[:4, 4:] / np.outer(
        np.sqrt(np.diag(cov)[:4]), np.sqrt(np.diag(cov)[4:])
    )
    assert np.max(np.abs(between)) > 1e-3
    for i, k in enumerate("ab"):
        block = slice(4 * i, 4 * i + 4)
        own = model.models[k]
        npt.assert_array_equal(own.covariance(), cov[block, block])
        npt.assert_allclose(own.params, model.params[block])
        assert own.maximum == model.maximum == "not proven"


# -- simulation ------------------------------------------------------------


def test_recovers_the_truth_where_midpoints_do_not():
    # 60 samples of 300 units inspected every 6 time units: the mean of
    # the joint estimates within four standard errors of the truth.
    truth = np.concatenate([TRUE["a"], TRUE["b"]])
    found, pulls = [], []
    for seed in range(60):
        _, x, Z, e = draw(300, 1000 + seed)
        X, c = windows(x, e, 6.0)
        model = Fit(X, Z, e, c=c)
        found.append(model.params)
        pulls.append((model.params - truth) / model.standard_errors())
    found, pulls = np.array(found), np.array(pulls)
    # (the coefficients; a shape has the known small-sample bias of every
    # maximum-likelihood fit)
    use = [2, 3, 6, 7]
    error = found.std(axis=0, ddof=1) / np.sqrt(60)
    assert np.all(np.abs(found.mean(axis=0) - truth)[use] < 4 * error[use])
    # and the standard errors of the right size: the pulls' spread, whose
    # own standard error at 60 samples is 0.09
    spread = pulls.std(axis=0, ddof=1)
    assert np.all((spread > 0.64) & (spread < 1.36))


# -- bounds ----------------------------------------------------------------


def test_the_all_cause_wald_bound_uses_the_joint_covariance(inspected):
    _, model = inspected
    t, z = 6.0, np.array([1.0, 0.5])

    def log_H(theta):
        a, b = np.split(theta, 2)
        return np.log(
            sum(
                (t / p[0]) ** p[1] * np.exp(p[2] * z[0] + p[3] * z[1])
                for p in (a, b)
            )
        )

    theta, se = model.params, model.standard_errors()
    step = 1e-4 * se
    g = np.array(
        [
            (log_H(theta + step * d) - log_H(theta - step * d)) / (2 * s)
            for d, s in zip(np.eye(8), step)
        ]
    )
    sd = np.sqrt(g @ model.covariance() @ g)
    H = np.exp(log_H(theta) + np.array([-1, 1]) * 1.959963984540054 * sd)
    npt.assert_allclose(np.ravel(model.cb(t, [z], on="Hf")), H, rtol=1e-5)


@pytest.mark.parametrize(
    "on, event", [("cif", "a"), ("sf", None), ("sf", "b")]
)
def test_the_lr_bound_is_where_the_profile_drops(inspected, on, event):
    # At the bound, the best likelihood with the value held there is
    # 3.841 / 2 below the maximum: found here by a penalised search.
    from scipy.optimize import NonlinearConstraint, minimize

    _, model = inspected
    t, z = [6.0], [[1.0, 0.5]]
    band = np.ravel(model.cb(t, z, event=event, on=on, method="lr"))
    se = model.standard_errors()

    def value(d):
        m = model.with_params(model.params + d * se)
        if on == "cif":
            return float(np.ravel(m.cif(t, z, event))[0])
        return float(np.ravel(m.sf(t, z, event))[0])

    assert band[0] < value(np.zeros(8)) < band[1]
    for end in band:
        res = minimize(
            lambda d: joint_neg_ll(model, model.params + d * se)
            - model.neg_ll(),
            np.zeros(8),
            method="SLSQP",
            constraints=NonlinearConstraint(value, end, end),
            options={"ftol": 1e-10, "maxiter": 200},
        )
        assert res.success
        npt.assert_allclose(res.fun, 3.841458820694124 / 2, atol=5e-3)


@pytest.mark.parametrize("method", ["bootstrap", "bca"])
def test_the_bootstrap_refits_the_joint_model(method):
    _, x, Z, e = draw(60, 31)
    X, c = windows(x, e, 4.0)
    model = Fit(X, Z[:, :1], e, c=c, model=ExponentialPH)
    t, rows = np.array([3.0, 8.0]), [[1.0], [0.0]]
    for on, event in (("cif", "a"), ("ff", None), ("ff", "b")):
        kwargs = dict(event=event, on=on, method=method, n_boot=40)
        band = model.cb(t, rows, random_state=1, **kwargs)
        again = model.cb(t, rows, random_state=1, **kwargs)
        npt.assert_array_equal(band, again)
        est = (
            model.cif(t, rows, event)
            if on == "cif"
            else model.ff(t, rows, event)
        )
        assert np.all(band[:, 0] < est) and np.all(est < band[:, 1])


def test_a_resample_missing_a_cause_with_unknown_causes_is_left_out():
    X = np.array([[0, 2], [2, 4], [4, 6], [0, 2], [2, 4], [6, 6]], float)
    e = np.array(["a", "a", "b", None, "a", None], dtype=object)
    c = np.array([2, 2, 2, 2, 2, 1])
    Z = np.array([[0.0], [1.0], [0.0], [1.0], [0.5], [0.2]])
    model = Fit(X, Z, e, c=c, model=ExponentialPH)
    with pytest.raises(NoFiniteMaximumError, match="unknown cause"):
        model._refit(np.array([1, 1, 0, 1, 1, 1]))


# -- other families and scales ---------------------------------------------


@pytest.mark.parametrize(
    "family",
    [
        {"a": LogNormalAFT, "b": WeibullPO},
        {
            "a": AcceleratedLife(Weibull, life_models.GeneralLogLinear),
            "b": WeibullPH,
        },
    ],
    ids=["AFT and PO", "AL and PH"],
)
def test_each_cause_can_have_its_own_family(family):
    _, x, Z, e = draw(80, 41)
    X, c = windows(x, e, 3.0)
    model = Fit(X, Z, e, c=c, model=family)
    assert model.maximum == "not proven"
    m = {k: model.models[k] for k in "ab"}
    total = 0.0
    for (lo, hi), z, k, flag in zip(X, Z, e, c):
        z = z[None, :]

        def S(u):
            return math.exp(-sum(float(f.Hf([u], z)[0]) for f in m.values()))

        if flag == 1:
            total -= math.log(S(lo))
        else:
            p = quad(
                lambda u: float(m[k].hf([u], z)[0]) * S(u),
                lo,
                hi,
                epsabs=0,
                epsrel=1e-9,
            )[0]
            total -= math.log(p)
    npt.assert_allclose(model.neg_ll(), total, rtol=1e-8)
    cov = model.covariance()
    assert np.isfinite(cov).all()
    # (an accelerated life model's alpha is its life model, held at 1)
    held = [v == "a: alpha" for v in model.covariance_names]
    held = np.array(held) & hasattr(family["a"], "life_model")
    npt.assert_array_equal(np.diag(cov) > 0, ~held)
    band = model.cb([4.0, 9.0], [[1.0, 0.0], [0.0, 1.0]], event="a")
    assert np.all(np.diff(band) > 0)


def test_the_units_of_time_and_covariates_do_not_matter(inspected):
    (X, Z, e, c), model = inspected
    far = Fit(1e4 * X, Z * [1.0, 20.0] + [0.0, 1000.0], e, c=c)
    assert far.maximum == "not proven"
    npt.assert_allclose(
        far.params[[1, 2, 5, 6]], model.params[[1, 2, 5, 6]], rtol=1e-3
    )
    npt.assert_allclose(
        far.params[[3, 7]] * 20, model.params[[3, 7]], rtol=1e-3
    )
    windows_seen = int((c == 2).sum())
    assert windows_seen == int((c != 1).sum())
    npt.assert_allclose(far.neg_ll(), model.neg_ll(), rtol=1e-8)
    t, rows = np.array([3.0, 8.0]), np.array([[1.0, 0.5], [0.0, -1.0]])
    moved = rows * [1.0, 20.0] + [0.0, 1000.0]
    for kwargs in ({"event": "a"}, {"on": "sf"}, {"event": "b", "on": "sf"}):
        npt.assert_allclose(
            far.cb(1e4 * t, moved, **kwargs),
            model.cb(t, rows, **kwargs),
            rtol=1e-3,
        )


def test_the_lr_bound_does_not_depend_on_where_the_covariates_are():
    _, x, Z, e = draw(60, 23)
    X, c = windows(x, e, 4.0)
    Z = Z[:, 1:]
    near = Fit(X, Z, e, c=c)
    far = Fit(1e4 * X, 20 * Z + 1000, e, c=c)
    npt.assert_allclose(
        far.cb([6e4], [[1010.0]], event="a", method="lr"),
        near.cb([6.0], [[0.5]], event="a", method="lr"),
        rtol=1e-3,
    )


def test_order_and_counts_do_not_matter(mixed):
    (X, Z, e, c, n, tl), model = mixed
    order = np.random.default_rng(1).permutation(np.repeat(np.arange(120), n))
    spread = Fit(X[order], Z[order], e[order], c=c[order], tl=tl[order])
    npt.assert_allclose(spread.params, model.params, rtol=1e-4)
    npt.assert_allclose(spread.neg_ll(), model.neg_ll(), rtol=1e-10)
    npt.assert_allclose(spread.bic(), model.bic(), rtol=1e-10)


# -- the ways in and out ---------------------------------------------------


def test_the_flags_can_be_read_from_the_times():
    _, x, Z, e = draw(60, 51)
    X, c = windows(x, e, 4.0)
    given = Fit(X, Z, e, c=c)
    npt.assert_array_equal(Fit(X, Z, e).params, given.params)
    open_ended = X.copy()
    open_ended[c == 1, 1] = np.inf
    npt.assert_array_equal(Fit(open_ended, Z, e).params, given.params)


def test_fit_from_df_takes_windows():
    _, x, Z, e = draw(60, 51)
    X, c = windows(x, e, 4.0)
    given = Fit(X, Z, e, c=c)
    df = pd.DataFrame(
        {
            "lo": X[:, 0],
            "hi": np.where(c == 1, np.nan, X[:, 1]),
            "arm": Z[:, 0],
            "dose": Z[:, 1],
            "cause": e,
        }
    )
    cls = ParametricCompetingRisksRegression
    args = dict(Z_cols=["arm", "dose"], e_col="cause")
    model = cls.fit_from_df(df, None, xl_col="lo", xr_col="hi", **args)
    npt.assert_array_equal(model.params, given.params)
    assert model.feature_names == ["arm", "dose"]
    df["t"] = np.where(c == 1, x, np.nan)
    df["lo"] = np.where(c == 1, np.nan, df["lo"])
    both = cls.fit_from_df(df, "t", xl_col="lo", xr_col="hi", **args)
    npt.assert_allclose(both.params, given.params, rtol=1e-10)
    with pytest.raises(ValueError, match="both xl_col and xr_col"):
        cls.fit_from_df(df, None, xl_col="lo", **args)
    with pytest.raises(ValueError, match="Give the times"):
        cls.fit_from_df(df, None, **args)


def test_the_model_is_saved_with_its_joint_covariance(inspected):
    _, model = inspected
    saved = model.to_dict()
    assert saved["schema"] == 8
    back = ParametricCompetingRisksRegression.from_dict(
        json.loads(json.dumps(saved))
    )
    npt.assert_array_equal(back.params, model.params)
    npt.assert_array_equal(back.covariance(), model.covariance())
    for name in ("neg_ll", "aic", "bic", "aic_c"):
        assert getattr(back, name)() == getattr(model, name)()
    t, rows = np.array([3.0, 8.0]), np.array([[1.0, 0.5], [0.0, -1.0]])
    for kwargs in ({"event": "a"}, {"on": "sf"}, {"event": "b", "on": "sf"}):
        npt.assert_allclose(
            back.cb(t, rows, **kwargs), model.cb(t, rows, **kwargs), rtol=1e-12
        )
    for method in ("lr", "bootstrap"):
        for kwargs in ({"event": "a"}, {"event": "b", "on": "sf"}):
            with pytest.raises(ValueError, match="from_dict"):
                back.cb(t, rows, method=method, **kwargs)


def test_a_model_at_other_parameters_has_no_joint_fit(inspected):
    _, model = inspected
    moved = model.with_params(model.params * 1.1)
    assert moved._joint is None and moved._joint_likelihood is None
    with pytest.raises(ValueError):
        moved.covariance()


# -- refusals --------------------------------------------------------------


def test_refusals_say_what_to_do():
    _, x, Z, e = draw(40, 61)
    X, c = windows(x, e, 4.0)
    exact = c.copy()
    exact[np.flatnonzero(c == 1)[0]] = 0
    with pytest.raises(ValueError):
        Fit(X, Z, e, c=exact)
    from surpyval import RoystonParmarPH, WeibullAH

    for fitter in (WeibullAH, RoystonParmarPH):
        with pytest.raises(ValueError, match="fitted jointly.*WeibullPH"):
            Fit(X, Z, e, c=c, model={"a": WeibullPH, "b": fitter})
    with pytest.raises(ValueError, match="fit_bayes does not take left"):
        ParametricCompetingRisksRegression.fit_bayes(X, Z, e, c=c)
    with pytest.raises(ValueError, match="fit_bayes does not take left"):
        ParametricCompetingRisksRegression.fit_bayes(X, Z, e)
    entry = np.zeros((40, 2))
    with pytest.raises(ValueError, match="left truncation"):
        Fit(X, Z, e, c=c, tl=entry)
    with pytest.raises(ValueError):
        Fit(X, Z[:-1], e, c=c)


def test_a_row_with_a_missing_covariate_is_left_out():
    _, x, Z, e = draw(60, 51)
    X, c = windows(x, e, 4.0)
    Z = Z.copy()
    Z[3, 1] = np.nan
    keep = np.arange(60) != 3
    with pytest.warns(UserWarning):
        model = Fit(X, Z, e, c=c)
    npt.assert_array_equal(
        model.params, Fit(X[keep], Z[keep], e[keep], c=c[keep]).params
    )


def test_a_cause_that_separates_is_said_to_have_no_maximum():
    # No failure of cause "b" at z = 1: its coefficient runs to minus
    # infinity.
    _, x, Z, e = draw(80, 71)
    X, c = windows(x, e, 4.0)
    Z = Z[:, :1]
    e[(e == "b") & (Z[:, 0] == 1)] = "a"
    with pytest.raises(NoFiniteMaximumError, match="cause 'b'.*'coef_0'"):
        Fit(X, Z, e, c=c)
    # (as a bootstrap's refit it runs, and says so)
    with fit_anyway(), pytest.warns(UserWarning, match="b: "):
        model = Fit(X, Z, e, c=c)
    assert model.maximum == "no finite maximum"


@pytest.mark.parametrize("family", ["PH", "AFT", "PO"])
def test_failures_at_ages_too_small_for_a_number_are_counted(family):
    # Issue 2382, with covariates: causes with shapes near 0 have many of
    # their failures at ages below 1e-300, which were left out of a window
    # from 0. At its covariates each cause is a life distribution, so the
    # chances of the two add up to 1 - S(3), which needs no integral; for
    # Weibull hazards each is that of the model without covariates too.
    rng = np.random.default_rng(1)
    fitter = {"PH": WeibullPH, "AFT": WeibullAFT, "PO": WeibullPO}[family]
    Z = np.array([[-1.0], [0.0], [2.0]])
    start = fitter.fit(rng.weibull(1.5, 40), rng.normal(size=(40, 1)))
    causes = [replace(joint.Cause.of(k, start), center=None) for k in "ab"]
    data = joint.JointRegression(
        causes,
        np.repeat([[0.0, 3.0]], 6, axis=0),
        np.repeat(Z, 2, axis=0),
        np.full(6, 2.0),
        np.ones(6),
        np.array(["a", "b"] * 3, dtype=object),
        None,
    )
    params = [[10.0, 0.01, 0.3], [5.0, 0.004, -0.4]]
    data.adapt(params)
    got = [np.exp(np.asarray(data.log_windows(i, params))) for i in (0, 1)]
    H = [
        np.asarray(fitter.Hf(np.full(3, 3.0), Z, *p), dtype=float)
        for p in params
    ]
    npt.assert_allclose(got[0] + got[1], -np.expm1(-H[0] - H[1]), rtol=1e-6)
    if family == "PO":
        return
    for z, chances in zip(Z[:, 0], np.transpose(got)):
        theta = []
        for alpha, beta, gamma in params:
            by = -gamma / beta if family == "PH" else -gamma
            theta += [alpha * np.exp(by * z), beta]
        plain = without.prepare(
            ["a", "b"],
            [Weibull, Weibull],
            np.array([[0.0, 3.0]] * 2),
            np.array([2, 2]),
            np.ones(2),
            np.array(["a", "b"], dtype=object),
            np.array([[-np.inf, np.inf]] * 2),
        )
        plain.adapt(np.array(theta))
        split = without.split(np.array(theta), plain.sizes)
        right = [
            without.window_probability(i, plain.rows[i], plain, split)[0]
            for i in (0, 1)
        ]
        npt.assert_allclose(chances, right, rtol=1e-11)


def test_a_law_that_spreads_out_without_end_keeps_its_chances():
    # As without covariates: every node of b's window from 0 was at an age
    # that rounds to 0.
    rng = np.random.default_rng(1)
    start = LogNormalAFT.fit(rng.weibull(1.5, 40), rng.normal(size=(40, 1)))
    Z = np.array([[-1.0], [0.0], [2.0]])
    data = joint.JointRegression(
        [replace(joint.Cause.of(k, start), center=None) for k in "ab"],
        np.repeat([[0.0, 3.0]], 6, axis=0),
        np.repeat(Z, 2, axis=0),
        np.full(6, 2.0),
        np.ones(6),
        np.array(["a", "b"] * 3, dtype=object),
        None,
    )
    params = [[1.1, 0.5, 0.3], [2e6, 4e6, -0.4]]
    data.adapt(params)
    got = sum(np.exp(np.asarray(data.log_windows(i, params))) for i in (0, 1))
    H = sum(
        np.asarray(LogNormalAFT.Hf(np.full(3, 3.0), Z, *p), dtype=float)
        for p in params
    )
    npt.assert_allclose(got, -np.expm1(-H), rtol=1e-9)


def test_the_covariance_at_an_estimate_of_0():
    # Two groups with the same windows: the coefficients are 0, by the
    # processor 1e-17 or 0 itself, and with 0 for their unit the information
    # was singular, which ended the fit in a LinAlgError
    information = np.array([[50.0, 3.0, 0.0], [3.0, 2.0, 0.4], [0, 0.4, 1.0]])
    right = np.linalg.inv(information)
    for size in (0.7, 1e-17, 1e-160, 0.0):
        found = joint._inverse_at(information, np.array([0.25, size, -size]))
        npt.assert_allclose(found, right, rtol=1e-12)
    model = Fit(
        [[1, 2], [2, 3], [1, 2], [2, 3]],
        [[0], [0], [1], [1]],
        ["a", "b", "a", "b"],
        c=[2, 2, 2, 2],
        model=ExponentialPH,
    )
    for cause in ("a", "b"):
        assert abs(model.models[cause].params[1]) < 1e-12
        se = model.models[cause].standard_errors()
        assert np.all(np.isfinite(se)) and np.all(se > 0)
