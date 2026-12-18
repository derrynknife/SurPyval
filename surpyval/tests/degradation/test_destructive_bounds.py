"""The Wald and likelihood-ratio bounds of a destructive degradation
model (#1633), checked against their definitions.

With a location-scale response the failure probability depends on the
parameters only through ``z(t) = (h(D_f) - beta0 - beta1 phi(t)) /
sigma`` (Meeker & Escobar 1998, sections 21.3 and 21.5).

- Wald: with a Normal response and complete data the maximum likelihood
  fit is least squares, ``sigma_hat**2 = RSS / n``, and the inverse
  observed information is closed form: ``sigma_hat**2 (X'X)^-1`` for the
  coefficients, ``1 / (2 n)`` for ``log sigma``, and no covariance between
  them. So ``Var(z_hat) = a' (X'X)^-1 a + z_hat**2 / (2 n)`` with ``a =
  (1, phi(t))``.
- Likelihood ratio: the profile deviance at each end of the bound on
  ``z``, found by an independent minimisation with ``z(t)`` held there,
  is the chi-squared critical value.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri
from scipy.stats import chi2

from surpyval import LogLogistic, Normal
from surpyval.degradation import DestructiveDegradation
from surpyval.degradation import _destructive_bounds as db

CRIT = chi2.ppf(0.95, 1)
T = np.array([40.0, 50.0])


def _strength():
    rng = np.random.default_rng(1)
    x = np.repeat([10.0, 20.0, 30.0, 40.0], 6)
    return x, np.exp(4.0 - 0.02 * x + rng.normal(0, 0.1, 24))


def test_wald_is_the_closed_form_of_a_normal_response():
    x, y = _strength()
    y = np.log(y)
    threshold = np.log(20.0)
    model = DestructiveDegradation.fit(
        x, y, threshold=threshold, distribution=Normal, transform="linear"
    )
    X = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    n = x.size
    sigma = np.sqrt(np.sum((y - X @ beta) ** 2) / n)
    np.testing.assert_allclose(model.beta, beta, rtol=1e-5)
    assert model.sigma == pytest.approx(sigma, rel=1e-5)
    xtx = np.linalg.inv(X.T @ X)
    for t in T:
        a = np.array([1.0, t])
        z = (threshold - a @ beta) / sigma
        se = np.sqrt(a @ xtx @ a + z**2 / (2 * n))
        q = ndtri(0.975)
        # decreasing degradation: F = Phi(z), rising with z
        expected = ndtr(np.array([z - q * se, z + q * se]))
        np.testing.assert_allclose(
            model.cb([t], on="ff", method="wald")[0], expected, rtol=1e-4
        )


@pytest.mark.parametrize("distribution", [None, Normal])
def test_lr_ends_are_on_the_critical_value(distribution):
    x, y = _strength()
    kw = {} if distribution is None else {"distribution": distribution}
    model = DestructiveDegradation.fit(x, y, threshold=20, **kw)
    nll, point = db._neg_ll(model), db._point(model)
    best = nll(point)
    target = float(db._h(model)(20.0))
    for t in T:
        phi = float(model._phi(np.array([t]))[0])
        for z0 in db.z_bounds(model, np.array([t]), "lr", 0.05, "two-sided")[
            0
        ]:

            def held(u, z0=z0, phi=phi):
                return nll(
                    np.array([target - u[0] * phi - z0 * np.exp(u[1]), *u])
                )

            res = minimize(
                held,
                point[1:],
                method="Nelder-Mead",
                options=dict(xatol=1e-12, fatol=1e-13, maxiter=20000),
            )
            assert 2 * (res.fun - best) == pytest.approx(CRIT, abs=1e-6)


@pytest.mark.parametrize("method", ["wald", "lr"])
def test_functions_and_sides_map_from_one_bound(method):
    x, y = _strength()
    model = DestructiveDegradation.fit(x, y, threshold=20)
    ff = model.cb(T, on="ff", method=method)
    assert np.all(ff[:, 0] <= model.ff(T)) and np.all(model.ff(T) <= ff[:, 1])
    np.testing.assert_allclose(
        model.cb(T, on="sf", method=method), 1 - ff[:, ::-1]
    )
    np.testing.assert_allclose(
        model.cb(T, on="Hf", method=method), -np.log(1 - ff)
    )
    # one side at alpha is the two-sided end at 2 alpha
    wide = model.cb(T, method=method, alpha_ci=0.1)
    np.testing.assert_allclose(
        model.cb(T, method=method, bound="lower"), wide[:, 0], rtol=1e-6
    )
    np.testing.assert_allclose(
        model.cb(T, method=method, bound="upper"), wide[:, 1], rtol=1e-6
    )
    # increasing degradation maps the other way round
    grow = DestructiveDegradation.fit(x, 100.0 / y, threshold=5.0)
    assert grow.direction == "increasing"
    band = grow.cb(T, on="ff", method=method)
    assert np.all(band[:, 0] <= grow.ff(T)) and np.all(
        grow.ff(T) <= band[:, 1]
    )


def test_refusals_say_why_and_what_to_do():
    x, y = _strength()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loglogistic = DestructiveDegradation.fit(
            x, y, threshold=20, distribution=LogLogistic
        )
    for method in ("wald", "lr"):
        with pytest.raises(ValueError, match="location-scale.*bootstrap"):
            loglogistic.cb([40.0], method=method)
    model = DestructiveDegradation.fit(x, y, threshold=20)
    model.data = None
    with pytest.raises(ValueError, match="fit data"):
        model.cb([40.0], method="lr")
    with pytest.raises(ValueError, match="no exact bound"):
        model.cb([40.0], method="exact")


@pytest.mark.parametrize("method", ["wald", "lr"])
def test_a_lognormal_response_is_the_normal_on_its_log(method):
    # h = log: a LogNormal response is the Normal fit of its log, with the
    # threshold's log; the same z, so the same bounds.
    x, y = _strength()
    lognormal = DestructiveDegradation.fit(x, y, threshold=20)
    normal = DestructiveDegradation.fit(
        x, np.log(y), threshold=np.log(20.0), distribution=Normal
    )
    np.testing.assert_allclose(
        lognormal.cb(T, method=method), normal.cb(T, method=method), rtol=1e-5
    )


@pytest.mark.parametrize("method", ["wald", "lr"])
def test_increasing_degradation_is_the_mirror_of_decreasing(method):
    # -y rises to -D_f as y falls to D_f: the same lives, so the same
    # failure probability and the same bounds on it.
    x, y = _strength()
    y = np.log(y)
    down = DestructiveDegradation.fit(
        x, y, threshold=np.log(20.0), distribution=Normal
    )
    up = DestructiveDegradation.fit(
        x, -y, threshold=-np.log(20.0), distribution=Normal
    )
    assert (down.direction, up.direction) == ("decreasing", "increasing")
    for on in ("ff", "sf", "Hf"):
        np.testing.assert_allclose(
            up.cb(T, on=on, method=method),
            down.cb(T, on=on, method=method),
            rtol=1e-5,
        )
        np.testing.assert_allclose(
            up.cb(T, on=on, method=method, bound="lower"),
            down.cb(T, on=on, method=method, bound="lower"),
            rtol=1e-5,
        )


def test_a_time_where_the_transform_is_at_its_limit_is_the_estimate():
    # log(0) is -inf: z is infinite there, and F is the estimate's, 0.
    x, y = _strength()
    model = DestructiveDegradation.fit(x, y, threshold=20, transform="log")
    for method in ("wald", "lr"):
        band = model.cb([0.0], on="ff", method=method)
        np.testing.assert_array_equal(band, [[model.ff(0.0), model.ff(0.0)]])


def test_the_model_pickles_after_a_likelihood_ratio_bound():
    import pickle

    x, y = _strength()
    model = DestructiveDegradation.fit(x, y, threshold=20)
    lr = model.cb(T, method="lr")
    back = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(back.cb(T, method="lr"), lr)


# -- the BCa interval of the case bootstrap ---------------------------------
def _resample_fits(x, y, n_boot, seed):
    """The fits to the case bootstrap's resamples of the specimens, drawn
    here as the model draws them: ``n`` specimens with replacement from a
    generator seeded ``seed``."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        idx = rng.integers(0, x.size, size=x.size)
        out.append(DestructiveDegradation.fit(x[idx], y[idx], threshold=20))
    return out


def test_bca_is_the_textbook_interval_of_the_refits():
    # Efron's BCa interval of sf(t), from refits and a jackknife (each
    # specimen left out in turn) fitted here, by the textbook formula
    # (_helpers.textbook_bca), is cb(method="bca")'s.
    from surpyval.tests._helpers import textbook_bca

    x, y = _strength()
    model = DestructiveDegradation.fit(x, y, threshold=20)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        refits = _resample_fits(x, y, 200, 3)
        jack = [
            DestructiveDegradation.fit(
                np.delete(x, i), np.delete(y, i), threshold=20
            )
            for i in range(x.size)
        ]
    for on in ("sf", "Hf"):
        for t in T:
            expected = textbook_bca(
                [getattr(m, on)(t) for m in refits],
                getattr(model, on)(t),
                [getattr(m, on)(t) for m in jack],
            )
            got = model.cb(t, on=on, method="bca", n_boot=200, random_state=3)
            np.testing.assert_allclose(got, expected, rtol=1e-9)


def test_bca_differs_from_the_percentile_interval_as_its_bias_goes():
    # sf(50) is 0.496 on 24 specimens, and its refits are skewed: 0.565
    # of them above the estimate (z0 < 0), so BCa reads both ends at lower
    # levels than the percentile interval, and moves it down.
    x, y = _strength()
    model = DestructiveDegradation.fit(x, y, threshold=20)
    kw = dict(n_boot=200, random_state=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        draws = np.array([m.sf(50.0) for m in _resample_fits(x, y, 200, 3)])
    assert np.mean(draws < model.sf(50.0)) < 0.45
    pct = model.cb(50.0, method="bootstrap", **kw)
    bca = model.cb(50.0, method="bca", **kw)
    assert bca[0] < pct[0] and bca[1] < pct[1]


def test_bca_contract():
    x, y = _strength()
    model = DestructiveDegradation.fit(x, y, threshold=20)
    kw = dict(method="bca", n_boot=50, random_state=4)
    two = model.cb(T, alpha_ci=0.2, **kw)
    lower = model.cb(T, alpha_ci=0.1, bound="lower", **kw)
    upper = model.cb(T, alpha_ci=0.1, bound="upper", **kw)
    assert two.shape == (2, 2) and lower.shape == (2,)
    np.testing.assert_array_equal(two, np.column_stack([lower, upper]))
    np.testing.assert_array_equal(two, model.cb(T, alpha_ci=0.2, **kw))
    assert np.all(two[:, 0] <= model.sf(T)) and np.all(
        model.sf(T) <= two[:, 1]
    )
    with pytest.raises(ValueError, match="n_boot"):
        model.cb(T, method="bca", n_boot=1)
    with pytest.raises(ValueError, match="alpha_ci"):
        model.cb(T, alpha_ci=0.0, **kw)
    with pytest.raises(ValueError, match="no exact bound"):
        model.cb(T, method="exact")
