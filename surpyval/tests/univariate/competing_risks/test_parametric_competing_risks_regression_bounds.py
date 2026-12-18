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

from surpyval import ExponentialPH, ParametricCompetingRisksRegression
from surpyval._bootstrap import percentile_interval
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
    with warnings.catch_warnings():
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

    by_hand = _refits_by_hand(X, Z, E, 200, 6)
    assert all(m is not None for m in by_hand)
    jack = [
        _fit(np.delete(X, i), np.delete(Z, i, axis=0), np.delete(E, i))
        for i in range(X.size)
    ]
    kw = dict(method="bca", n_boot=200, random_state=6)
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
