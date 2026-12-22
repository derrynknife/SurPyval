"""The bootstrap and BCa bounds on the mean of an additive hazards model
whose baseline starts at 0 (a Weibull, an exponential, ...), at a row
where the mean is not defined (#2006).

The hazard is ``h_0(x) + beta'(Z - center)``. Where it turns negative
the model is no distribution and ``mean()`` is ``nan``; the bootstrap
gave such a row a number, and counted the refits it turned negative for
as if they had a mean. The bounds on the whole line were right (#1939).

The reference is independent of the package's mean: each refit's mean by
direct numerical integration of the hazard written out, its percentile
interval formed from those values.
"""

import warnings

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtri

import surpyval as sp
from surpyval._bootstrap import percentile_interval
from surpyval.tests.conformance.registry import CASE_BY_NAME
from surpyval.univariate.regression import _bootstrap
from surpyval.utils.no_maximum import BootstrapRefitWarning

N_BOOT, SEED = 12, 1


def _fit(center=False, name="WeibullAH"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return getattr(sp, name).fit(
            **CASE_BY_NAME["NormalAH"].data(), center=center
        )


@pytest.fixture(scope="module")
def plain():
    return _fit()


def _caught(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = call()
    return got, caught


def _of_mean_cb(caught, method):
    return [
        str(w.message)
        for w in caught
        if str(w.message).startswith(f"mean_cb(method={method!r})")
    ]


def _weibull_mean(params, z, center):
    """The mean life of an additive hazards Weibull, by quadrature. Where
    ``b = beta'(z - center) < 0``, ``nan`` if the hazard is negative at a
    time some units reach: with a shape above 1 it is from 0 on (``h_0``
    is 0 there), and below 1 from where ``h_0`` has fallen to ``-b``."""
    alpha, beta = params[:2]
    b = float(np.dot(params[2:], np.asarray(z) - np.asarray(center)))

    def sf(t):
        return np.exp(-((t / alpha) ** beta) - b * t)

    end = np.inf
    if b < 0:
        if beta > 1:
            return np.nan
        end = alpha * (-b * alpha / beta) ** (1 / (beta - 1))
        if sf(end) > 1e-15:
            return np.nan
        end = min(end, 1000 * alpha)
    return quad(sf, 0, end, epsabs=1e-13, epsrel=1e-12, limit=500)[0]


@pytest.mark.parametrize("bound", ["two-sided", "lower"])
def test_refits_with_no_mean_are_left_out_and_counted(plain, bound):
    # At [0, 1.8] some of the 12 refits have beta'Z < 0; at [1, 1.5]
    # every one has a mean.
    rows = np.array([[0.0, 1.8], [1.0, 1.5]])
    fits = _bootstrap.refits(plain, N_BOOT, SEED).draws.fits
    means = np.array(
        [[_weibull_mean(f.params, z, f.center) for z in rows] for f in fits]
    )
    lacking = np.isnan(means).sum(axis=0)
    assert 0 < 2 * lacking[0] <= N_BOOT and lacking[1] == 0
    got, caught = _caught(
        lambda: plain.mean_cb(
            rows,
            method="bootstrap",
            n_boot=N_BOOT,
            random_state=SEED,
            bound=bound,
        )
    )
    for i in range(2):
        defined = means[~np.isnan(means[:, i]), i]
        np.testing.assert_allclose(
            got[i], percentile_interval(defined, 0.05, bound), rtol=1e-7
        )
    (said,) = _of_mean_cb(caught, "bootstrap")
    assert said == (
        f"mean_cb(method='bootstrap'): {lacking[0]} of the 12 bootstrap "
        "refits have no mean at 1 of the 2 covariate rows (their additive "
        "hazard h_0(x) + beta'Z turns negative somewhere, or their "
        "parameters ran off, so they are not distributions there): they are "
        "left out, and the bound is from the refits that have one. Use "
        "method='wald', which needs no refits."
    )


@pytest.mark.parametrize("method", ["bootstrap", "bca"])
def test_a_row_with_no_mean_has_a_nan_bound_said_so(method):
    # Centred, WeibullAH's hazard is negative near 0 at [0, 1]: mean() is
    # nan there, and the bound was [6.98, 13.44] with no word of it.
    model = _fit(center=True)
    rows = np.array([[0.0, 1.0], [1.0, 1.5]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert np.isnan(model.mean(rows)).tolist() == [True, False]
    kwargs = {"method": method, "n_boot": 3, "random_state": SEED}
    for bound, shape in (("two-sided", (2, 2)), ("lower", (2,))):
        got, caught = _caught(
            lambda: model.mean_cb(rows, bound=bound, **kwargs)
        )
        assert got.shape == shape
        assert np.all(np.isnan(got[0])) and np.all(np.isfinite(got[1]))
        (said,) = _of_mean_cb(caught, method)
        assert said == (
            f"mean_cb(method={method!r}): the mean is not defined at the "
            "estimate itself at 1 of the 2 covariate rows (mean() is nan "
            "there), so the bound is nan there. Use rows where the model is "
            "a distribution, or a proportional hazards model (WeibullPH), "
            "which has no such limit."
        )
        # (nothing said of a bound that was not asked of the refits)
        assert not [w for w in caught if "could be used" in str(w.message)]
    # Alone, too
    got, caught = _caught(lambda: model.mean_cb(rows[0], **kwargs))
    assert got.shape == (2,) and np.all(np.isnan(got))
    assert len(_of_mean_cb(caught, method)) == 1
    assert not [w for w in caught if "could be used" in str(w.message)]


@pytest.mark.parametrize("method", ["bootstrap", "bca"])
def test_past_half_the_bound_is_refused_and_wald_named(plain, method):
    z = [1.0, -3.0]
    assert np.isfinite(plain.mean(z))
    lacking = sum(
        np.dot(f.params[2:], z) < 0
        for f in _bootstrap.refits(plain, N_BOOT, 2).draws.fits
    )
    assert 2 * lacking > N_BOOT
    got, caught = _caught(
        lambda: plain.mean_cb(z, method=method, n_boot=N_BOOT, random_state=2)
    )
    assert np.all(np.isnan(got))
    (refused,) = [
        str(w.message)
        for w in caught
        if issubclass(w.category, BootstrapRefitWarning)
        and "is refused" in str(w.message)
    ]
    assert refused.startswith(
        "The bootstrap bound on the mean at covariate row 0 is refused "
        f"(nan): {lacking} of the 12 kept refits lack it"
    )
    assert "Use method='wald'" in refused
    assert "method='lr'" not in refused


def test_an_exponential_baseline_has_a_mean_down_to_its_rate():
    # Its hazard is the rate + beta'Z at every time: the mean is one over
    # it, and is defined while it is positive, not while beta'Z is.
    model = _fit(name="ExponentialAH")
    z = np.array([0.0, -1.0])
    rate = np.array(
        [
            f.params[0] + np.dot(f.params[1:], z)
            for f in _bootstrap.refits(model, N_BOOT, SEED).draws.fits
        ]
    )
    assert float(np.dot(model.params[1:], z)) < 0 < float(model.hf(1.0, z))
    assert np.sum(rate < 0) == 4
    got, caught = _caught(
        lambda: model.mean_cb(
            z, method="bootstrap", n_boot=N_BOOT, random_state=SEED
        )
    )
    np.testing.assert_allclose(
        got, percentile_interval(1 / rate[rate > 0], 0.05, "two-sided")
    )
    (said,) = _of_mean_cb(caught, "bootstrap")
    assert "4 of the 12 bootstrap refits have no mean at 1 of the 1" in said


@pytest.mark.parametrize(
    "baseline",
    [
        "Weibull",
        "Exponential",
        "Gamma",
        "Gompertz",
        "LogNormal",
        "ExpoWeibull",
    ],
)
def test_a_refits_mean_is_the_one_mean_gives(baseline):
    # What the refits are read by, against mean() of the model at the same
    # parameters, the rows with none included: baselines whose least
    # hazard is 0, is a parameter, or is not known.
    d = CASE_BY_NAME["NormalAH"].data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.AH(getattr(sp, baseline)).fit(**d, center=True)
        rows = np.array([[0.0, -2.0], [0.0, 1.0], [0.0, 1.8], [1.0, 1.5]])
        rng = np.random.default_rng(0)
        k = model.k_dist
        seen = []
        for step in (0.0, 0.1, 0.1):
            p = np.array(model.params, dtype=float)
            p[:k] *= np.exp(rng.normal(0, step, k))
            p[k:] += rng.normal(0, step, p.size - k)
            mean = model.with_params(p).mean(rows)
            np.testing.assert_allclose(
                model._additive_mean(rows, p), mean, rtol=1e-8
            )
            seen.extend(np.isnan(mean))
    assert set(seen) == {True, False}


@pytest.fixture(scope="module")
def falling():
    # A Weibull baseline of shape 0.77: its hazard falls to 0. At Z = 0.6
    # the hazard is negative from t = 2e7 on, where no unit is left
    # (sf < 1e-300), so the mean is defined.
    rng = np.random.default_rng(21)
    Z = rng.uniform(0, 2, (100, 1)).round(2)
    x = (10 * rng.weibull(0.8, 100) / (1 + 0.2 * Z[:, 0])).round(3) + 0.001
    model = sp.WeibullAH.fit(x=x, Z=Z, center=True)
    alpha, beta, coef = model.params
    h_0 = beta / alpha * (1e8 / alpha) ** (beta - 1)
    assert beta < 1 and h_0 + coef * (0.6 - model.center[0]) < 0
    return model


def test_refits_negative_only_past_every_life_have_a_mean(falling):
    # sf rises again from there: read a million typical lives out, the
    # refits' means were infinite.
    z = [0.6]
    fits = _bootstrap.refits(falling, N_BOOT, SEED).draws.fits
    means = np.array([_weibull_mean(f.params, z, f.center) for f in fits])
    below = [np.dot(f.params[2:], z - np.asarray(f.center)) for f in fits]
    assert np.all(np.isfinite(means)) and np.sum(np.array(below) < 0) > 6
    got, caught = _caught(
        lambda: falling.mean_cb(
            z, method="bootstrap", n_boot=N_BOOT, random_state=SEED
        )
    )
    np.testing.assert_allclose(
        got, percentile_interval(means, 0.05, "two-sided"), rtol=1e-7
    )
    assert not _of_mean_cb(caught, "bootstrap")


def test_the_wald_bound_on_a_mean_negative_only_past_every_life(falling):
    # It was [inf, inf], with no warning.
    z, theta = [0.6], np.array(falling.params, dtype=float)
    mean = _weibull_mean(theta, z, falling.center)
    grad = np.zeros(3)
    for i, step in enumerate(1e-4 * np.abs(theta)):
        up, down = theta.copy(), theta.copy()
        up[i], down[i] = theta[i] + step, theta[i] - step
        grad[i] = (
            _weibull_mean(up, z, falling.center)
            - _weibull_mean(down, z, falling.center)
        ) / (2 * step)
    se = np.sqrt(grad @ falling.covariance() @ grad)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = falling.mean_cb(z, alpha_ci=0.05)
    assert falling.mean(z) == pytest.approx(mean, rel=1e-8)
    np.testing.assert_allclose(
        got, mean * np.exp(ndtri([0.025, 0.975]) * se / mean), rtol=1e-4
    )


@pytest.mark.parametrize("method", ["bootstrap", "bca"])
def test_a_shape_held_at_1_is_the_exponential(method):
    rng = np.random.default_rng(5)
    Z = rng.uniform(0, 2, (60, 1))
    x = rng.exponential(10, 60) / (1 + 0.5 * Z[:, 0])
    held = sp.WeibullAH.fit(x=x, Z=Z, center=True, fixed={"beta": 1})
    plain = sp.ExponentialAH.fit(x=x, Z=Z, center=True)
    # (the hazard is the rate less 0.05 there: positive at every time)
    got, wanted = (
        m.mean_cb([0.2], method=method, n_boot=30, random_state=SEED)
        for m in (held, plain)
    )
    np.testing.assert_allclose(got, wanted, rtol=1e-5)
