"""The likelihood-ratio and bootstrap bounds of
``ParametricCompetingRisksRegression`` on a cause's cumulative incidence
and the all-cause functions at covariates (#1635), against their
textbook definitions:

- the likelihood-ratio bound is the set of values whose profile deviance
  over every cause's parameters is within the chi-squared critical value
  (Cox & Hinkley 1974 §9.3; Meeker & Escobar 1998 §8.3), over the product
  of the causes' likelihoods (Kalbfleisch & Prentice 2002 §8.2). With
  exponential proportional-hazards causes the log-likelihood and the
  cumulative incidence are written out here, and the deviance at each
  end, found by an independent constrained maximisation, is the critical
  value. With one cause it is the cause's own regression bound;
- the bootstrap is the percentile interval of the model refitted to
  multinomial resamples of the units (Efron & Tibshirani 1993 ch. 13),
  with a cause that has no failure in a resample at its limit.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import chi2

from surpyval import (
    ExponentialAH,
    ExponentialPH,
    ParametricCompetingRisksRegression,
    WeibullPH,
)
from surpyval._bootstrap import percentile_interval
from surpyval.univariate.regression._no_maximum import fit_anyway
from surpyval.utils.rng import as_generator

CRIT = float(chi2.ppf(0.95, 1))


def _data(n=60, seed=1):
    rng = np.random.default_rng(seed)
    Z = rng.binomial(1, 0.5, (n, 1)).astype(float)
    ta = rng.exponential(10, n) * np.exp(-0.5 * Z[:, 0])
    tb = rng.exponential(15, n)
    cens = rng.exponential(30, n)
    first = np.minimum(np.minimum(ta, tb), cens)
    x = first.round(3)
    e = np.where(first == cens, None, np.where(ta < tb, "a", "b")).astype(
        object
    )
    return x, Z, e


X, Z, E = _data()


def _fit(x=X, Z=Z, e=E, **kw):
    # (a resample with no maximum is fitted, as the bootstrap's refits are)
    with warnings.catch_warnings(), fit_anyway():
        warnings.simplefilter("ignore")
        return ParametricCompetingRisksRegression.fit(
            x, Z, e, model=ExponentialPH, **kw
        )


@pytest.fixture(scope="module")
def expo():
    return _fit()


def _nll(v):
    """The two exponential PH causes' negative log-likelihood at
    ``log(rate_a), coef_a, log(rate_b), coef_b``, written out."""
    out = 0.0
    for k, (log_rate, coef) in zip(("a", "b"), v.reshape(2, 2)):
        eta = log_rate + coef * Z[:, 0]
        out -= np.sum(eta[E == k])
        out += np.sum(np.exp(eta) * X)
    return out


def _cif_a(v, t, z):
    """Cause a's cumulative incidence at ``t`` and covariate ``z``:
    ``h_a / (h_a + h_b) (1 - exp(-(h_a + h_b) t))``."""
    h = [np.exp(lr + c * z) for lr, c in v.reshape(2, 2)]
    total = h[0] + h[1]
    return h[0] / total * -np.expm1(-total * t)


def _constrained_deviance(v_hat, nll_hat, constraint):
    res = minimize(
        _nll,
        v_hat,
        method="SLSQP",
        constraints=[{"type": "eq", "fun": constraint}],
        options={"ftol": 1e-13, "maxiter": 500},
    )
    assert res.success, res.message
    return 2.0 * (res.fun - nll_hat)


def _v_hat(model):
    p = model._estimates()
    return np.array([np.log(p[0]), p[1], np.log(p[2]), p[3]])


def test_exponential_ph_cif_bound_is_where_the_deviance_is_crit(expo):
    v_hat = _v_hat(expo)
    nll_hat = _nll(v_hat)
    assert nll_hat == pytest.approx(expo.neg_ll(), rel=1e-10)
    t, z = 6.0, 1.0
    assert _cif_a(v_hat, t, z) == pytest.approx(
        float(expo.cif(t, [z], "a")), rel=1e-8
    )
    lo, hi = expo.cb(t, [z], "a", method="lr")
    assert lo < _cif_a(v_hat, t, z) < hi
    for end in (lo, hi):
        dev = _constrained_deviance(
            v_hat, nll_hat, lambda v: _cif_a(v, t, z) / end - 1.0
        )
        assert dev == pytest.approx(CRIT, abs=1e-3)


def test_exponential_ph_all_cause_bound_is_where_the_deviance_is_crit(expo):
    v_hat = _v_hat(expo)
    nll_hat = _nll(v_hat)
    t, z = 6.0, 0.0
    lo, hi = expo.cb(t, [z], on="Hf", method="lr")

    def H(v):
        return sum(np.exp(lr + c * z) for lr, c in v.reshape(2, 2)) * t

    for end in (lo, hi):
        dev = _constrained_deviance(v_hat, nll_hat, lambda v: H(v) / end - 1)
        assert dev == pytest.approx(CRIT, abs=1e-3)
    np.testing.assert_allclose(
        expo.cb(t, [z], on="sf", method="lr"), np.exp(-np.array([hi, lo]))
    )
    # One side at alpha is the end of the two-sided bound at 2 alpha.
    assert expo.cb(t, [z], on="sf", bound="lower", method="lr") == (
        pytest.approx(expo.cb(t, [z], on="sf", alpha_ci=0.1, method="lr")[0])
    )


def test_one_cause_is_the_cause_regressions_own_bound():
    e = np.where(E == None, None, "fail").astype(object)  # noqa: E711
    model = _fit(e=e)
    own = model.models["fail"]
    t = np.array([3.0, 8.0])
    rows = np.array([[0.0], [1.0]])
    np.testing.assert_allclose(
        model.cb(t, rows, "fail", method="lr"),
        own.cb(t, rows, on="ff", method="lr"),
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        model.cb(t, rows, on="sf", method="lr"),
        own.cb(t, rows, on="sf", method="lr"),
        rtol=1e-5,
    )


def _refits_by_hand(x, Z, e, n_boot, seed):
    rng = as_generator(seed)
    out = []
    for _ in range(n_boot):
        drawn = rng.multinomial(x.size, np.full(x.size, 1.0 / x.size))
        keep = drawn > 0
        if not np.any(e[keep] == "b"):
            out.append(None)
            continue
        out.append(_fit(x[keep], Z[keep], e[keep], n=drawn[keep]))
    return out


def test_bootstrap_is_the_percentile_interval_of_the_refits(expo):
    t = np.array([3.0, 9.0])
    rows = np.array([[1.0], [0.0]])
    by_hand = _refits_by_hand(X, Z, E, 30, 5)
    assert all(m is not None for m in by_hand)
    cif = np.array([m.cif(t, rows, "a") for m in by_hand])
    sf = np.array([m.sf(t, rows) for m in by_hand])
    np.testing.assert_allclose(
        expo.cb(t, rows, "a", method="bootstrap", n_boot=30, random_state=5),
        percentile_interval(cif, 0.05),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        expo.cb(
            t,
            rows,
            on="sf",
            bound="lower",
            method="bootstrap",
            n_boot=30,
            random_state=5,
        ),
        percentile_interval(sf, 0.05, "lower"),
        rtol=1e-6,
    )


def test_bootstrap_keeps_a_cause_with_no_failure_at_its_limit():
    # Cause b fails once: a resample without it has b's hazard at 0, so
    # its cumulative incidence there is 0. (With one failure b's
    # coefficient has no finite maximum in the other resamples either:
    # every refit is counted in the warning.)
    e = np.where(E == "b", None, E).astype(object)
    e[np.flatnonzero(E == "b")[0]] = "b"
    model = _fit(e=e)
    by_hand = _refits_by_hand(X, Z, e, 40, 3)
    at_limit = sum(m is None for m in by_hand)
    assert 5 < at_limit < 30
    t, rows = np.array([5.0]), np.array([[1.0]])
    with pytest.warns(UserWarning, match="40 with no finite maximum"):
        band = model.cb(
            t, rows, "b", method="bootstrap", n_boot=40, random_state=3
        )
    cif_b = np.array(
        [[0.0] if m is None else m.cif(t, rows, "b") for m in by_hand]
    )
    np.testing.assert_allclose(band, percentile_interval(cif_b, 0.05))
    assert band[0, 0] == 0.0


def test_a_restored_model_refuses_and_says_what_to_use(expo):
    back = ParametricCompetingRisksRegression.from_dict(expo.to_dict())
    with pytest.raises(ValueError, match="method='lr'.*cause 'a'.*'wald'"):
        back.cb(5.0, [1.0], "a", method="lr")
    with pytest.raises(ValueError, match="method='bootstrap'.*method='wald'"):
        back.cb(5.0, [1.0], on="sf", method="bootstrap")
    # Before any failure can happen there is nothing to bound.
    np.testing.assert_array_equal(
        expo.cb([0.0], [1.0], "a", method="lr"), [[0.0, 0.0]]
    )


def test_an_aliased_coefficient_is_held_at_zero():
    # A duplicated covariate column: the second coefficient is aliased
    # (held at 0), so the bound is that of the fit without it.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        twice = ParametricCompetingRisksRegression.fit(
            X, np.hstack([Z, Z]), E, model=ExponentialPH
        )
    once = _fit()
    np.testing.assert_allclose(
        twice.cb(5.0, [[1.0, 1.0]], "a", method="lr"),
        once.cb(5.0, [[1.0]], "a", method="lr"),
        rtol=1e-6,
    )


def test_a_model_at_other_parameters_has_no_bootstrap_or_likelihood(expo):
    other = expo.with_params(expo._estimates() * [3.0, 1.0, 3.0, 1.0])
    with pytest.raises(ValueError, match="no rows to resample"):
        other.cb(5.0, [1.0], "a", method="bootstrap", n_boot=5)
    with pytest.raises(ValueError, match="built from parameters") as err:
        other.cb(5.0, [1.0], "a", method="lr")
    # (it has no covariance either, so no other method is named)
    assert "method='wald'" not in str(err.value)


# -- the BCa interval of the case bootstrap --------------------------------
def test_bca_is_the_textbook_interval_of_the_refits(expo):
    # Efron's BCa interval (_helpers.textbook_bca), from the public fits
    # to the resamples drawn here and a jackknife fitted here (each unit
    # left out), is method="bca"'s, on an incidence and the all-cause sf.
    from surpyval.tests._helpers import textbook_bca

    by_hand = _refits_by_hand(X, Z, E, 60, 6)
    assert all(m is not None for m in by_hand)
    jack = [
        _fit(np.delete(X, i), np.delete(Z, i, axis=0), np.delete(E, i))
        for i in range(X.size)
    ]
    kw = dict(method="bca", n_boot=60, random_state=6)
    row = np.array([[1.0]])
    for on, event in (("cif", "a"), ("sf", None)):

        def statistic(m):
            f = m.cif(5.0, row, "a") if on == "cif" else m.sf(5.0, row)
            return float(np.ravel(f)[0])

        expected = textbook_bca(
            [statistic(m) for m in by_hand],
            statistic(expo),
            [statistic(m) for m in jack],
        )
        np.testing.assert_allclose(
            np.ravel(expo.cb(5.0, row, event, on=on, **kw)),
            expected,
            rtol=1e-6,
        )


def test_bca_contract(expo):
    kw = dict(method="bca", n_boot=40, random_state=2)
    t = np.array([3.0, 9.0])
    rows = np.array([[1.0], [0.0]])
    two = expo.cb(t, rows, "a", alpha_ci=0.2, **kw)
    lower = expo.cb(t, rows, "a", alpha_ci=0.1, bound="lower", **kw)
    upper = expo.cb(t, rows, "a", alpha_ci=0.1, bound="upper", **kw)
    assert two.shape == (2, 2) and lower.shape == (2,)
    np.testing.assert_array_equal(two, np.column_stack([lower, upper]))
    np.testing.assert_array_equal(
        two, expo.cb(t, rows, "a", alpha_ci=0.2, **kw)
    )
    other = expo.with_params(expo._estimates() * [3.0, 1.0, 3.0, 1.0])
    with pytest.raises(ValueError, match="no rows to resample"):
        other.cb(5.0, [1.0], "a", method="bca", n_boot=5)


def _issue_1944_fit(model_a):
    """The issue's data and fit: cause b additive hazards with an
    exponential baseline, whose coefficient is negative."""
    rng = np.random.default_rng(0)
    Z = rng.uniform(0, 1, (60, 1))
    t1 = rng.weibull(1.5, 60) * 10 / (1 + Z[:, 0])
    t2 = rng.weibull(1.5, 60) * 12
    e = np.where(t1 < t2, "a", "b")
    x = np.minimum(t1, t2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ParametricCompetingRisksRegression.fit(
            x, Z, e, model={"a": model_a, "b": ExponentialAH}
        )
    return model, x, Z, e


def test_issue_1944_cif_at_inf_is_its_limit():
    # The cumulative incidence at inf of an additive hazards cause was nan
    # (H = inf - inf in its ff), though it has a finite limit. It is the
    # limit: the value at large finite times, and an independent quadrature
    # of h_b S_a S_b over time.
    from scipy.integrate import quad

    model, *_ = _issue_1944_fit(WeibullPH)
    assert model.models["b"].params[1] < 0
    at = model.cif([np.inf, 1e3, 1e6], [[0.5]], "b")
    np.testing.assert_allclose(at, at[0], rtol=1e-12)
    a, b = model.models["a"], model.models["b"]

    def integrand(u):
        rows = [[0.5]]
        return float(b.hf(u, rows) * a.sf(u, rows) * b.sf(u, rows))

    with np.errstate(all="ignore"):
        expected = quad(integrand, 0, np.inf, epsabs=1e-13, epsrel=1e-11)[0]
    assert at[0] == pytest.approx(expected, rel=1e-8)
    both = model.probability_of_cause([[0.5]], "a") + at[0]
    assert both == pytest.approx(1.0, rel=1e-9)
    # At Z = 0 it was inf * 0, nan for every additive baseline.
    at_zero = model.cif([np.inf, 1e6], [[0.0]], "b")
    assert np.isfinite(at_zero[0])
    assert at_zero[0] == pytest.approx(at_zero[1], rel=1e-12)


def test_issue_1944_lr_cif_band_of_an_additive_cause_is_an_interval():
    # It was [est, est] with no warning: the point was skipped as if
    # certain, as cif(inf) was nan.
    model, *_ = _issue_1944_fit(WeibullPH)
    est = float(model.cif(4.0, [[0.5]], "b"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lo, hi = model.cb(4.0, [[0.5]], "b", on="cif", method="lr")
    assert 0 < lo < est < hi < 1


def test_issue_1944_lr_cif_band_is_where_the_deviance_is_crit():
    # Both causes additive with an exponential baseline: the hazards are
    # constant, h_k = rate_k + coef_k z, so the likelihood and the
    # cumulative incidence are written out, and the deviance at each end
    # of the band, by an independent constrained maximisation over the
    # model's support (h_k >= 0 at every observed row), is the critical
    # value.
    model, x, Z, e = _issue_1944_fit(ExponentialAH)
    z = Z[:, 0]
    t, z0 = 4.0, 0.5

    def nll(v):
        out = 0.0
        for k, (rate, coef) in zip(("a", "b"), v.reshape(2, 2)):
            h = rate + coef * z
            with np.errstate(invalid="ignore"):
                out -= np.sum(np.log(h[e == k]))
            out += np.sum(h * x)
        return out

    def cif_b(v):
        ha, hb = (rate + coef * z0 for rate, coef in v.reshape(2, 2))
        return hb / (ha + hb) * -np.expm1(-(ha + hb) * t)

    v_hat = np.asarray(model._estimates(), dtype=float)
    nll_hat = nll(v_hat)
    assert nll_hat == pytest.approx(model.neg_ll(), rel=1e-10)
    est = float(model.cif(t, [[z0]], "b"))
    assert cif_b(v_hat) == pytest.approx(est, rel=1e-8)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lo, hi = model.cb(t, [[z0]], "b", on="cif", method="lr")
    assert 0 < lo < est < hi < 1
    support = [
        {
            "type": "ineq",
            "fun": lambda v, k=k, s=s: v[2 * k] + v[2 * k + 1] * s,
        }
        for k in (0, 1)
        for s in (z.min(), z.max())
    ]
    for end in (lo, hi):
        res = minimize(
            nll,
            v_hat,
            method="SLSQP",
            constraints=[
                {"type": "eq", "fun": lambda v, end=end: cif_b(v) / end - 1}
            ]
            + support,
            options={"ftol": 1e-13, "maxiter": 500},
        )
        assert res.success, res.message
        assert 2.0 * (res.fun - nll_hat) == pytest.approx(CRIT, abs=1e-3)


def test_issue_2167_an_incidence_that_has_levelled_off_has_its_bounds():
    # Nearly every unit is ended by the other cause by about 4. After it
    # the incidence is level, and its bounds came back as the estimate
    rng = np.random.default_rng(20)
    a, c = 100 * rng.weibull(1.3, 200), 3 * rng.weibull(6, 200)
    Z = rng.uniform(0, 1, (200, 1))
    e = np.where(a < c, "wear", "early").astype(object)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ParametricCompetingRisksRegression.fit(
            np.minimum(a, c), Z, e, model=ExponentialPH
        )
    row = [[0.5]]
    late = 1e3
    est = float(model.cif(late, row, "wear"))
    # (level, to rounding: the last bit is the processor's)
    level = float(model.cif(np.inf, row, "wear"))
    assert est == pytest.approx(level, rel=1e-12, abs=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = np.ravel(model.cb(late, row, "wear", on="cif", method="lr"))
        near = np.ravel(model.cb(60.0, row, "wear", on="cif", method="lr"))
    assert got[0] < 0.8 * est < est < 0.8 * got[1]
    np.testing.assert_allclose(got, near, rtol=1e-5)
