"""Regressions on a discrete baseline (#2236): the probability
``S(k - 1 | Z) - S(k | Z)`` of each failure, against the same model fitted
as a continuous one on intervals, against the likelihood written out from
the baseline's survival alone, and against the discrete-time regression;
and the refusals of the families that do not take one."""

import copy
import pickle

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import expit, logit

import surpyval as sp
from surpyval.univariate.regression._count_life import first_reaching
from surpyval.univariate.regression.life_at import LifeAtCovariates
from surpyval.utils.no_maximum import NoFiniteMaximumError

Q, BETA, COEF = 0.6, 1.4, 0.6
BASELINES = {
    "DiscreteWeibull": (sp.DiscreteWeibull, (0.7, 1.3)),
    "Geometric": (sp.Geometric, (0.3,)),
    "NegativeBinomial": (sp.NegativeBinomial, (3.0, 0.5)),
    "BetaGeometric": (sp.BetaGeometric, (6.0, 9.0)),
    "Poisson": (sp.Poisson, (2.5,)),
    "Discretize(Weibull)": (sp.Discretize(sp.Weibull), (4.0, 1.6)),
}


def ph_counts(n, seed, coef=COEF):
    rng = np.random.default_rng(seed)
    Z = rng.integers(0, 2, n).astype(float)[:, None]
    H = -np.log(rng.random(n)) * np.exp(-coef * Z[:, 0])
    k = np.ceil((H / -np.log(Q)) ** (1 / BETA))
    end = rng.integers(2, 8, n)
    return np.minimum(k, end).astype(float), (k > end).astype(int), Z


def as_weibull(params):
    """A WeibullPH's parameters as the PH(DiscreteWeibull)'s."""
    alpha, beta, *coefs = params
    return np.array([np.exp(-(alpha**-beta)), beta, *coefs])


def as_intervals(x, c):
    """The rows of a discrete life (``x`` as ``[xl, xr]``) as those of the
    continuous life it counts: a failure at ``k`` is in ``(k - 1, k]``."""
    xi, ci = np.array(x, dtype=float), np.array(c)
    if xi.ndim == 1:
        xi = np.column_stack([xi, xi])
    fail = ci == 0
    first = fail & (xi[:, 1] == 1)
    ci[fail], ci[first] = 2, -1
    xi[fail & ~first, 0] -= 1
    return xi, ci


@pytest.fixture(scope="module")
def data():
    return ph_counts(400, 1)


@pytest.fixture(scope="module")
def ph(data):
    x, c, Z = data
    return sp.PH(sp.DiscreteWeibull).fit(x, Z, c)


@pytest.fixture(scope="module")
def po(data):
    x, c, Z = data
    return sp.PO(sp.DiscreteWeibull).fit(x, Z, c)


def _hessian(f, p, h=3e-3):
    """Fourth-order central differences."""
    steps = [(-2, 1 / 12), (-1, -8 / 12), (1, 8 / 12), (2, -1 / 12)]
    d = np.diag(h * np.maximum(np.abs(p), 0.1))
    return np.array(
        [
            [
                sum(
                    a * b * f(p + u * d[i] + v * d[j])
                    for u, a in steps
                    for v, b in steps
                )
                / (d[i, i] * d[j, j])
                for j in range(p.size)
            ]
            for i in range(p.size)
        ]
    )


def mixed_rows(n=300, seed=22):
    """Every kind of row: exact, right, left and interval censored, some
    truncated on either side or both, with counts."""
    rng = np.random.default_rng(seed)
    x, c, Z = ph_counts(n, seed)
    xl, xr, tl, tr = x.copy(), x.copy(), np.zeros(n), np.full(n, np.inf)
    kind = rng.integers(0, 6, n)
    left = (kind == 1) & (c == 0)
    xl[left] = xr[left] = x[left] + rng.integers(0, 2, n)[left]
    c[left] = -1
    interval = (kind == 2) & (c == 0) & (x > 1)
    xl[interval] -= 1
    xr[interval] += 1
    c[interval] = 2
    late = (kind >= 3) & (kind < 5) & (xl > 1) & (c != -1)
    tl[late] = 1
    seen = (kind >= 4) & (c == 0)
    tr[seen] = 8
    return dict(
        x=np.column_stack([xl, xr]),
        c=c,
        Z=np.column_stack([Z[:, 0], rng.normal(size=n)]),
        n=rng.integers(1, 4, n),
        tl=tl,
        tr=tr,
    )


@pytest.mark.parametrize("weighted", [False, True])
def test_ph_is_the_weibull_ph_on_intervals(weighted):
    """``S(k | Z) = exp(-e^(beta'Z) (k / alpha)^beta)`` at each count is
    the WeibullPH's survival, and a failure at ``k`` is a failure in ``(k -
    1, k]`` of its life: one likelihood, for every kind of row."""
    d = mixed_rows()
    if weighted:
        d["w"] = np.random.default_rng(3).uniform(0.5, 2.0, len(d["c"]))
    assert {-1, 0, 1, 2} == set(d["c"])
    m = sp.PH(sp.DiscreteWeibull).fit(**d)
    xi, ci = as_intervals(d["x"], d["c"])
    w = sp.WeibullPH.fit(**{**d, "x": xi, "c": ci})
    # (units seen through windows: neither is known to be concave)
    assert m.maximum == w.maximum == "not proven"
    np.testing.assert_allclose(m.params, as_weibull(w.params), rtol=2e-5)
    assert m.neg_ll() == pytest.approx(w.neg_ll(), rel=1e-10)
    if not weighted:
        # the information, from differences of the WeibullPH's likelihood
        # (its own standard errors, where its exact second derivative is
        # nan, are themselves of a cruder difference: 4e-4 out here)
        def neg_ll(p):
            return float(w.model.neg_ll(w.data, *p))

        cov = np.linalg.inv(_hessian(neg_ll, w.params))
        np.testing.assert_allclose(
            m.standard_errors()[1:], np.sqrt(np.diag(cov))[1:], rtol=1e-6
        )
        # the Wald band is on the logit, the scale of every baseline
        # without one of its own (the WeibullPH's is on log H)
        z = np.array([[1.0, 0.5]])
        for k in (1.0, 3.0, 6.0):

            def logit_sf(p):
                return logit(w.model.sf(np.array([k]), z, *p).item())

            ends = np.diag(1e-5 * np.abs(w.params))
            g = [
                (logit_sf(w.params + e) - logit_sf(w.params - e))
                / (2 * e.sum())
                for e in ends
            ]
            half = 1.959963984540054 * np.sqrt(g @ cov @ g)
            np.testing.assert_allclose(
                np.ravel(m.cb(k, z[0])),
                expit(logit_sf(w.params) + np.array([-half, half])),
                rtol=1e-5,
            )


def test_the_issues_numbers(ph):
    np.testing.assert_allclose(
        ph.params, [0.6367211813, 1.5143715372, 0.6536251518], rtol=1e-5
    )
    assert ph.df(np.arange(1.0, 200), Z=[1.0]).sum() == pytest.approx(1.0)


@pytest.mark.parametrize("name", BASELINES)
@pytest.mark.parametrize("family", [sp.PH, sp.PO])
def test_functions_agree_with_the_baselines_survival(family, name):
    dist, base = BASELINES[name]
    k = np.arange(0.0, 60.0)
    S0 = np.asarray(dist.sf(k, *base), dtype=float)
    model = family(dist)
    for eta in (-1.2, 0.0, 0.9):
        phi = np.exp(eta)
        if family is sp.PH:
            S = S0**phi
        else:
            S = phi * S0 / (1 - S0 + phi * S0)
        S_before = np.append(1.0, S[:-1])
        p = (*base, eta)
        one = np.ones((1, 1))
        f = np.asarray(model.df(k, one, *p))
        np.testing.assert_allclose(model.sf(k, one, *p), S, rtol=1e-11)
        np.testing.assert_allclose(f, S_before - S, rtol=1e-8, atol=1e-14)
        np.testing.assert_allclose(
            np.asarray(model.hf(k, one, *p)) * S_before, f, atol=1e-14
        )
        assert f.sum() + S[-1] == pytest.approx(1.0, abs=1e-12)


def test_a_covariate_of_no_effect_is_the_distribution_itself():
    for dist, base in BASELINES.values():
        k = np.arange(0.0, 30.0)
        for family in (sp.PH, sp.PO):
            for fn in ("sf", "ff", "df", "hf", "Hf"):
                np.testing.assert_allclose(
                    getattr(family(dist), fn)(k, np.ones((1, 1)), *base, 0.0),
                    getattr(dist, fn)(k, *base),
                    rtol=1e-10,
                    atol=1e-15,
                )


def test_the_mass_keeps_its_digits_far_out():
    """Where the difference of two survivals is 0 or has lost its digits:
    a tiny step (``log f = log(phi d H_0) - H``), and the deep tail."""
    m = sp.PH(sp.Geometric)
    p, eta = 1e-12, -3.0
    got = m.log_df(np.array([1.0, 5.0]), np.ones((1, 1)), p, eta)
    np.testing.assert_allclose(got, eta + np.log(p), rtol=1e-12)
    H = -np.log(0.5) * np.e
    got = m.log_df(np.array([1001.0]), np.ones((1, 1)), 0.5, 1.0)
    np.testing.assert_allclose(got, -1000 * H + np.log(-np.expm1(-H)))


@pytest.mark.parametrize("family", [sp.PH, sp.PO])
@pytest.mark.parametrize("name", ["DiscreteWeibull", "Poisson"])
def test_the_fit_maximises_the_likelihood_written_out(family, name, data):
    dist = BASELINES[name][0]
    x, c, Z = data
    m = family(dist).fit(x, Z, c)
    k_dist = len(dist.parameter_names)

    def neg_ll(p):
        phi = np.exp(Z[:, 0] * p[-1])

        def S(k):
            S0 = np.asarray(dist.sf(np.maximum(k, 0.0), *p[:k_dist]))
            if family is sp.PH:
                return S0**phi
            return phi * S0 / (1 - S0 + phi * S0)

        with np.errstate(all="ignore"):
            ll = np.log(np.where(c == 0, S(x - 1) - S(x), S(x))).sum()
        return -ll if np.isfinite(ll) else 1e10

    proven = family is sp.PH and name == "DiscreteWeibull"
    assert m.maximum == ("verified" if proven else "not proven")
    assert m.neg_ll() == pytest.approx(neg_ll(m.params), rel=1e-10)
    best = minimize(
        neg_ll,
        m.params * 1.1,
        method="Nelder-Mead",
        options=dict(xatol=1e-9, fatol=1e-11, maxiter=5000),
    )
    np.testing.assert_allclose(m.params, best.x, rtol=2e-4)


def test_geometric_ph_is_the_constant_discrete_time_hazard(data):
    x, c, Z = data
    m = sp.PH(sp.Geometric).fit(x, Z, c)
    d = sp.DiscreteTimeRegression.fit(x, Z, c, baseline="constant")
    k = np.arange(1.0, 8.0)
    intercept, coef = d.params
    at = (-np.expm1(-np.exp(intercept)), coef)
    for z in (0.0, 1.0):
        for on in ("sf", "hf"):
            got = getattr(m.model, on)(k, np.array([[z]]), *at)
            np.testing.assert_allclose(got, getattr(d, on)(k, [z]), rtol=1e-10)
    assert m.model.neg_ll(m.data, *at) == pytest.approx(d.neg_ll(), rel=1e-12)
    # and the two fits stop at one maximum
    assert np.all(np.abs(m.params - at) < 1e-3 * m.standard_errors())


def test_recovers_a_known_truth():
    """n = 20000 from the true model: each estimate within 4 standard
    errors (seed, size and limit fixed beforehand)."""
    x, c, Z = ph_counts(20000, 2236)
    m = sp.PH(sp.DiscreteWeibull).fit(x, Z, c)
    truth = np.array([Q, BETA, COEF])
    assert np.all(np.abs(m.params - truth) < 4 * m.standard_errors())


# -- predictions ------------------------------------------------------------


@pytest.mark.parametrize("name", BASELINES)
@pytest.mark.parametrize("family", [sp.PH, sp.PO])
def test_qf_is_the_first_count_to_reach_p(family, name, data):
    x, c, Z = data
    dist, base = BASELINES[name]
    m = family(dist).fit(x, Z, c, fixed=dict(zip(dist.parameter_names, base)))
    k = np.arange(0.0, 400.0)
    p = np.array([0.001, 0.1, 0.5, 0.9, 0.999])
    for z in (-1.0, 0.0, 2.0):
        F = m.ff(k, [z])
        expected = [k[np.argmax(F >= v)] for v in p]
        np.testing.assert_array_equal(m.qf(p, [z]), expected)
        # and qf inverts ff at every count
        inside = k[1:12][F[1:12] < 1 - 1e-10]
        np.testing.assert_array_equal(m.qf(m.ff(inside, [z]), [z]), inside)
    np.testing.assert_array_equal(m.qf([0.0, 1.0], [1.0]), [0.0, np.inf])


def test_random_draws_from_the_mass(ph, po):
    n = 40000
    for m in (ph, po):
        x, Z = m.random(n, [[1.0]], random_state=5)
        assert np.all(x == np.round(x)) and x.min() == 1
        assert Z.shape == (n, 1)
        k = np.arange(1.0, 7.0)
        f = m.df(k, [1.0])
        share = (x[:, None] == k).mean(axis=0)
        assert np.all(np.abs(share - f) < 5 * np.sqrt(f * (1 - f) / n))
        assert isinstance(m.at([1.0]), LifeAtCovariates)
        assert np.all(m.at([1.0]).random(50, random_state=1) % 1 == 0)


def test_a_draw_past_the_quantile_function_is_a_count():
    """A multiplier so small that ``1 - exp(-H_0)`` rounds to 1."""
    f = sp.PH(sp.Geometric)
    x, _ = f.random(200, [[1.0]], 0.5, -8.0, random_state=1)
    assert np.all(x == np.round(x)) and x.max() > 1000


def test_means_are_sums_over_the_counts(ph, po):
    k = np.arange(0.0, 500.0)
    for m in (ph, po):
        for z in (0.0, 1.0):
            S = m.sf(k, [z])
            assert m.mean([z]) == pytest.approx(S.sum(), rel=1e-12)
            assert m.mean([z]) == pytest.approx(
                np.sum(k * m.df(k, [z])), rel=1e-10
            )
            assert m.rmst(3.0, [z])["rmst"] == pytest.approx(S[:3].sum())
            assert m.rmst(3.5, [z])["rmst"] == pytest.approx(
                S[:3].sum() + 0.5 * S[3]
            )
        np.testing.assert_allclose(
            m.cs(2.0, 3.0, [1.0]), m.sf(5.0, [1.0]) / m.sf(3.0, [1.0])
        )


def test_a_mean_that_does_not_settle_is_refused(data):
    x, c, Z = data
    m = sp.PH(sp.BetaGeometric).fit(x, Z, c, fixed={"a": 0.5, "b": 1.0})
    with pytest.raises(ValueError, match="Use qf"):
        m.mean([0.0])


# -- bounds -------------------------------------------------------------------


@pytest.mark.parametrize("which", ["ph", "po"])
@pytest.mark.parametrize("on", ["sf", "hf", "df"])
def test_lr_bounds_are_the_profiles(which, on, request):
    """At each limit the least deviance over the parameters that give that
    value, found by a constrained minimiser, is the chi-square's."""
    m = request.getfixturevalue(which)
    fn = getattr(m.model, on)

    def value(p):
        return np.ravel(fn(np.array([2.0]), np.ones((1, 1)), *p))[0]

    def deviance(p):
        return 2 * (m.model.neg_ll(m.data, *p) - m.neg_ll())

    limits = np.ravel(m.cb(2.0, [1.0], on=on, method="lr"))
    assert limits[0] < value(m.params) < limits[1]
    for limit in limits:
        res = minimize(
            deviance,
            m.params,
            method="SLSQP",
            bounds=[(0.05, 0.98), (0.2, 5.0), (-5.0, 5.0)],
            constraints=dict(
                type="eq", fun=lambda p, v=limit: 100 * (value(p) - v)
            ),
            options=dict(ftol=1e-10, maxiter=200),
        )
        assert res.success
        assert value(res.x) == pytest.approx(limit, abs=1e-8)
        assert res.fun == pytest.approx(3.841458820694124, rel=1e-3)


@pytest.mark.parametrize("method", ["wald", "lr", "bootstrap"])
def test_every_bound_holds_the_estimate(ph, method):
    how = dict(method=method)
    if method == "bootstrap":
        how.update(n_boot=40, random_state=1)
    for on in ("sf", "ff", "Hf", "hf", "df"):
        lo, hi = np.ravel(ph.cb(3.0, [1.0], on=on, **how))
        value = float(np.ravel(getattr(ph, on)(3.0, [1.0]))[0])
        assert lo < value < hi
        assert on == "Hf" or hi < 1
    lo, hi = np.ravel(ph.param_cb("coef_0", **how))
    assert lo < ph.params[2] < hi
    lo, hi = np.ravel(ph.mean_cb([1.0], **how))
    assert lo < ph.mean([1.0]) < hi
    lo, hi = np.ravel(ph.rmst_cb(4.0, [1.0], **how))
    assert lo < ph.rmst(4.0, [1.0])["rmst"] < hi


@pytest.mark.parametrize("method", ["wald", "lr", "bootstrap"])
def test_quantile_bounds_invert_the_band_on_ff(ph, method):
    how = dict(method=method)
    if method == "bootstrap":
        how.update(n_boot=40, random_state=1)
    p = np.array([0.1, 0.7])
    got = ph.quantile_cb(p, [0.0], **how)
    k = np.arange(0.0, 12.0)
    band = ph.cb(k, [0.0], on="ff", **how)
    expected = [
        [k[np.argmax(band[:, 1] >= v)], k[np.argmax(band[:, 0] >= v)]]
        for v in p
    ]
    np.testing.assert_array_equal(got, expected)
    lower = ph.quantile_cb(0.7, [0.0], bound="lower", **how)
    upper = ph.cb(k, [0.0], on="ff", bound="upper", **how)
    assert float(lower) == k[np.argmax(upper >= 0.7)]
    assert np.all(got[:, 0] <= ph.qf(p, [0.0]))
    assert np.all(got[:, 1] >= ph.qf(p, [0.0]))


def test_bound_check_refits_at_the_bounds(ph):
    for on in ("ff", "df"):
        assert ph.bound_check(2.0, on=on, Z=[1.0]).agrees
    with pytest.raises(ValueError, match="moves in steps"):
        ph.bound_check(0.5, on="quantile", Z=[1.0])


@pytest.mark.parametrize("block", [1, 2, 3, 1023])
def test_first_reaching_is_the_first_count(block):
    asked = []

    def values(k):
        asked.append(k.size)
        return 1 - 0.999**k

    k = np.arange(0.0, 20000.0)
    for level in (0.0, 1e-4, 0.001, 0.0011, 0.5, 0.9, 0.99999):
        expected = k[np.argmax(values(k) >= level)]
        asked.clear()
        assert first_reaching(values, level, block) == expected
        assert max(asked) <= block
    assert first_reaching(lambda k: 0 * k, 0.5, block) == np.inf


def test_wald_bounds_on_the_mass_stay_probabilities():
    x = np.array([1.0, 1, 1, 2, 1, 2, 1, 2])
    Z = np.array([0.0, 0, 0, 0, 1, 1, 1, 1])
    m = sp.PH(sp.Geometric).fit(x, Z)
    for on in ("hf", "df"):
        band = m.cb([1.0, 2.0], [0.0], on=on, alpha_ci=0.01)
        assert np.all((band > 0) & (band < 1))


# -- time-varying covariates ------------------------------------------------


def _tvc(n=250, seed=8):
    """Units whose covariate switches from 0 to 1 at a whole count."""
    rng = np.random.default_rng(seed)
    switch = rng.integers(1, 4, n).astype(float)
    H = -np.log(rng.random(n)) / -np.log(Q)
    early = switch**BETA
    late = ((H - early) / np.exp(COEF) + early).clip(0) ** (1 / BETA)
    k = np.ceil(np.where(H <= early, H ** (1 / BETA), late))
    end = np.full(n, 7.0)
    x, c = np.minimum(k, end), (k > end).astype(int)
    one = x <= switch
    two = np.flatnonzero(~one)
    return dict(
        i=np.r_[np.arange(n), two],
        xl=np.r_[np.zeros(n), switch[two]],
        xr=np.r_[np.where(one, x, switch), x[two]],
        c=np.r_[np.where(one, c, 1), c[two]],
        Z=np.r_[np.zeros(n), np.ones(two.size)],
    )


@pytest.fixture(scope="module")
def tvc_model():
    return sp.PH(sp.DiscreteWeibull).fit_tvc(**_tvc())


def test_fit_tvc_is_the_interval_form(tvc_model):
    d = _tvc()
    xi, ci = as_intervals(d["xr"], d["c"])
    w = sp.WeibullPH.fit(x=xi, Z=d["Z"], c=ci, tl=d["xl"])
    np.testing.assert_allclose(
        tvc_model.params, as_weibull(w.params), rtol=2e-5
    )
    assert tvc_model.neg_ll() == pytest.approx(w.neg_ll(), rel=1e-9)


@pytest.mark.parametrize("family", [sp.PH, sp.PO])
def test_survival_along_a_schedule_is_the_product_of_the_steps(family):
    m = family(sp.DiscreteWeibull).fit_tvc(**_tvc())
    path = [[0.0], [1.0]]
    k = np.arange(1.0, 7.0)
    stays = [1 - m.hf(j, [0.0 if j <= 2 else 1.0]) for j in k]
    got = m.sf_tvc(k, path, xl=[0.0, 2.0])
    np.testing.assert_allclose(got, np.cumprod(stays), rtol=1e-10)
    band = m.cb_tvc(k, path, xl=[0.0, 2.0])
    assert np.all((band[:, 0] < got) & (got < band[:, 1]))


def test_along_a_path_what_is_not_carried_is_refused(tvc_model):
    path = sp.CovariatePath.from_points([0, 5], [0.0, 1.0])
    with pytest.raises(ValueError, match="StepSchedule"):
        tvc_model.sf_tvc([2.0], path)
    with pytest.raises(ValueError, match="whole counts"):
        tvc_model.sf_tvc([4.0], [[0.0], [1.0]], xl=[0.0, 1.5])
    for name, value in (("mean_tvc", ()), ("qf_tvc", (0.5,))):
        with pytest.raises(ValueError, match="discrete baseline"):
            getattr(tvc_model, name)(*value, [[0.0], [1.0]], xl=[0.0, 2.0])


# -- the rest of the fitted model ---------------------------------------------


def test_round_trips(ph, po):
    k = np.arange(1.0, 6.0)
    for m in (ph, po):
        for again in (
            type(m).from_dict(m.to_dict()),
            pickle.loads(pickle.dumps(m)),
            copy.deepcopy(m),
        ):
            np.testing.assert_allclose(again.df(k, [1.0]), m.df(k, [1.0]))
            np.testing.assert_array_equal(
                again.qf([0.2, 0.8], [1.0]), m.qf([0.2, 0.8], [1.0])
            )


@pytest.mark.parametrize("name", BASELINES)
@pytest.mark.parametrize("family", [sp.PH, sp.PO])
def test_a_saved_model_is_marked_and_an_old_one_refused(family, name, data):
    x, c, Z = data
    dist, base = BASELINES[name]
    m = family(dist).fit(x, Z, c, fixed=dict(zip(dist.parameter_names, base)))
    saved = m.to_dict()
    assert saved["schema"] == 8 and saved["counts_likelihood"] is True
    k = np.arange(1.0, 6.0)
    for again in (sp.from_dict(saved), sp.from_json(m.to_json())):
        np.testing.assert_array_equal(again.df(k, [1.0]), m.df(k, [1.0]))
        assert again.to_dict()["schema"] == 8
    # As SurPyval 0.34 wrote it, and either mark without the other
    old = {k: v for k, v in saved.items() if k != "counts_likelihood"}
    for bad in ({**old, "schema": 1}, old, {**saved, "schema": 7}):
        with pytest.raises(ValueError, match="0.34 or before"):
            sp.from_dict(bad)
    # A continuous baseline's document is as it was
    plain = sp.WeibullPH.fit(x, Z, c).to_dict()
    assert "counts_likelihood" not in plain and plain["schema"] < 8


@pytest.mark.parametrize("family", [sp.PH, sp.PO])
def test_counts_from_0(family):
    """Poisson's first count is 0, whose probability is ``1 - S(0 | Z)``."""
    rng = np.random.default_rng(4)
    x = rng.poisson(2, 80).astype(float)
    Z = rng.integers(0, 2, 80).astype(float)
    assert (x == 0).any()
    m = family(sp.Poisson).fit(x, Z)

    def S(k):
        S0 = np.asarray(sp.Poisson.sf(np.maximum(k, 0), m.params[0]))
        phi = np.exp(m.params[1] * Z)
        S1 = S0**phi if family is sp.PH else phi * S0 / (1 - S0 + phi * S0)
        return np.where(k < 0, 1.0, S1)

    expected = -np.log(S(x - 1) - S(x)).sum()
    assert m.neg_ll() == pytest.approx(expected, rel=1e-12)
    k = np.arange(0.0, 80.0)
    f = m.df(k, [1.0])
    assert f.sum() == pytest.approx(1.0, abs=1e-12)
    assert m.mean([1.0]) == pytest.approx(np.sum(k * f), rel=1e-10)
    # Start-stop rows: entering at 0 is having survived count 0
    rows = dict(i=np.arange(80), xr=x, c=np.zeros(80, int), Z=Z)
    t = family(sp.Poisson).fit_tvc(xl=np.full(80, -1.0), **rows)
    np.testing.assert_allclose(t.params, m.params, rtol=1e-5)
    late = {key: v[x > 0] for key, v in rows.items()}
    with pytest.warns(UserWarning, match="survived count 0"):
        family(sp.Poisson).fit_tvc(xl=np.zeros((x > 0).sum()), **late)


def test_center_and_fixed_are_one_likelihood(data):
    x, c, Z = data
    a = sp.PH(sp.DiscreteWeibull).fit(x, Z, c)
    b = sp.PH(sp.DiscreteWeibull).fit(x, Z, c, center=True)
    k = np.arange(1.0, 7.0)
    np.testing.assert_allclose(a.df(k, [1.0]), b.df(k, [1.0]), rtol=1e-4)
    np.testing.assert_array_equal(a.qf([0.1, 0.9], [1]), b.qf([0.1, 0.9], [1]))
    g = sp.PH(sp.DiscreteWeibull).fit(x, Z, c, fixed={"beta": 1.0})
    geometric = sp.PH(sp.Geometric).fit(x, Z, c)
    gap = np.array([1 - g.params[0], g.params[2]]) - geometric.params
    assert np.all(np.abs(gap) < 1e-3 * geometric.standard_errors())


def test_a_penalised_fit_uses_the_mass(data):
    x, c, Z = data
    m = sp.PH(sp.DiscreteWeibull).fit(x, Z, c, penalizer=1e-9)
    np.testing.assert_allclose(
        m.params, sp.PH(sp.DiscreteWeibull).fit(x, Z, c).params, rtol=1e-3
    )


# -- refusals -----------------------------------------------------------------


@pytest.mark.parametrize("family", [sp.PH, sp.PO])
def test_times_off_the_counts_are_refused(family):
    fitter = family(sp.DiscreteWeibull)
    Z = [0.0, 1.0, 0.0, 1.0]
    with pytest.raises(ValueError, match="whole numbers"):
        fitter.fit([1.0, 2.5, 3.0, 2.0], Z)
    with pytest.raises(ValueError, match="whole numbers"):
        fitter.fit([1.0, 2.0, 3.0, 2.0], Z, tl=[0.0, 0.5, 0.0, 0.0])


def test_a_distribution_that_is_no_life_is_refused():
    for dist in (sp.Binomial, sp.Bernoulli, sp.FixedEventProbability):
        for family in (sp.PH, sp.PO):
            with pytest.raises(ValueError, match="not the distribution of a"):
                family(dist)


def test_bayes_and_diagnose_are_refused(ph, data):
    x, c, Z = data
    with pytest.raises(ValueError, match="WeibullPH.fit_bayes"):
        sp.PH(sp.DiscreteWeibull).fit_bayes(x, Z, c)
    with pytest.raises(NotImplementedError, match="discrete baseline"):
        ph.diagnose()


def test_several_causes_or_states_refuse_one():
    x, e = [1.0, 2, 3, 2, 1, 3], ["a", "b", "a", "b", "a", "b"]
    Z = [0.0, 1, 0, 1, 1, 0]
    model = sp.PH(sp.DiscreteWeibull)
    with pytest.raises(ValueError, match="tie at a count"):
        sp.ParametricCompetingRisksRegression.fit(x, Z, e, model=model)
    with pytest.raises(ValueError, match="continuous baseline"):
        sp.ParametricMultiStateRegression.fit(
            [1.0, 2, 3, 2],
            Z=[0.0, 1, 0, 1],
            e=["failed"] * 4,
            state=["working"] * 4,
            model=model,
        )


# -- what is proven ----------------------------------------------------------


@pytest.mark.parametrize("name", ["DiscreteWeibull", "Geometric"])
def test_ph_is_proven_as_the_continuous_regression_on_intervals(name, data):
    """Without windows PH on these two is WeibullPH and ExponentialPH on
    intervals, whose likelihoods are concave: both are proven, and at one
    maximum. A unit of the Geometric that entered late keeps the proof."""
    x, c, Z = data
    twin = {"DiscreteWeibull": sp.WeibullPH, "Geometric": sp.ExponentialPH}
    m = sp.PH(BASELINES[name][0]).fit(x, Z, c)
    xi, ci = as_intervals(x, c)
    w = twin[name].fit(xi, Z, ci)
    assert m.maximum == w.maximum == "verified"
    assert 0 <= m.maximum_gap <= 1e-6
    assert m.neg_ll() == pytest.approx(w.neg_ll(), abs=2e-6)
    if name == "Geometric":
        late = sp.PH(sp.Geometric).fit(x + 2, Z, c, tl=np.full(x.size, 2.0))
        assert late.maximum == "verified"
        np.testing.assert_allclose(late.params, m.params, rtol=1e-3)


@pytest.mark.parametrize("family", [sp.PH, sp.PO])
@pytest.mark.parametrize("name", list(BASELINES))
def test_a_group_with_no_failure_is_refused_by_name(family, name, data):
    x, c, Z = data
    c = np.where(Z[:, 0] == 1, 1, c)
    with pytest.raises(NoFiniteMaximumError, match="'coef_0' grows without"):
        family(BASELINES[name][0]).fit(x, Z, c)


def test_failures_on_one_count_are_refused():
    with pytest.raises(NoFiniteMaximumError, match="is on count 3, and no"):
        sp.PH(sp.DiscreteWeibull).fit([3, 3, 3, 3], [0, 1, 0, 1], [0] * 4)


def test_a_baseline_with_no_best_fit_alone_says_so():
    """Lives whose hazard rises have no best BetaGeometric (its hazard
    falls), with covariates or not: a warning, and no error of the starting
    values."""
    rng = np.random.default_rng(3)
    z = rng.integers(0, 2, 200).astype(float)
    x = np.ceil(8 * (rng.exponential(size=200) * np.exp(-0.5 * z)) ** 0.67)
    c = (x > 12).astype(int)
    with pytest.warns(UserWarning, match="No finite maximum"):
        m = sp.PH(sp.BetaGeometric).fit(np.minimum(x, 12), z, c)
    assert m.maximum == "no finite maximum"


@pytest.mark.parametrize("name", ["DiscreteWeibull", "Geometric"])
def test_ph_does_not_depend_on_the_covariates_origin(name, data):
    x, c, Z = data
    dist = BASELINES[name][0]
    m, far = (sp.PH(dist).fit(x, z, c) for z in (Z, Z + 5.0))
    assert far.neg_ll() == pytest.approx(m.neg_ll(), abs=2e-6)
    np.testing.assert_allclose(far.params[-1], m.params[-1], rtol=1e-3)
    np.testing.assert_allclose(
        far.sf([1, 3, 6], [[6.0]]), m.sf([1, 3, 6], [[1.0]]), rtol=1e-3
    )
    # a constant column is the baseline's own
    with pytest.warns(UserWarning, match="aliased"):
        alone = sp.PH(dist).fit(x, np.column_stack([Z, np.ones(x.size)]), c)
    assert np.isnan(alone.params[-1])
