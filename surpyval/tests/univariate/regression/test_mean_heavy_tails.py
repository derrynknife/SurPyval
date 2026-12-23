"""The mean life of a regression whose survival is still there a million
typical lives on, or whose typical life is at 0 or below it (#2040).

The bounds on the mean read the mean at each parameter vector they try. It
was called infinite where the survival a million medians past the start was
above 1e-12, which a log-logistic life with a shape of 1.5 is with a finite
mean, and where the median gave no scale: a Normal baseline with a negative
median, more than half of the units failed at 0. ``mean_cb`` was then
``[inf, inf]``, with no warning.

The means here are closed forms or one-dimensional integrals written out in
the tests; the likelihood-ratio bounds are checked by the likelihood
maximised over the parameters with that mean, whose deviance is the
critical value at a bound.
"""

import warnings

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.special import gamma
from scipy.stats import chi2, norm

import surpyval as sp
from surpyval.tests._helpers import no_warnings
from surpyval.univariate.regression.tvc_path import integrate_to_infinity

ROW = np.array([[0.3]])


def _loglogistic_mean(alpha, shape):
    return alpha * (np.pi / shape) / np.sin(np.pi / shape)


def _regression_data(shape, n=60, seed=3):
    """Log-logistic lives of scale ``10 exp(-0.4 z)``."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(0, 1, (n, 1))
    x = 10 * (1 / rng.random(n) - 1) ** (1 / shape) * np.exp(-0.4 * Z[:, 0])
    return x, Z


@pytest.fixture(scope="module")
def heavy():
    """A fitted shape between 1 and 2: a finite mean, no variance."""
    x, Z = _regression_data(1.4)
    model = sp.AFT(sp.LogLogistic).fit(x, Z=Z)
    assert 1.2 < model.params[1] < 1.8
    return model, x, Z


@pytest.fixture(scope="module")
def infinite():
    """A fitted shape just below 1: an infinite mean at the estimate, a
    finite one over part of the likelihood region."""
    x, Z = _regression_data(1.1, seed=2)
    model = sp.AFT(sp.LogLogistic).fit(x, Z=Z)
    assert 0.9 < model.params[1] < 1
    return model, x, Z


def _nll(x, Z, alpha, shape, coefficient):
    s = shape * (np.log(x) + coefficient * Z[:, 0] - np.log(alpha))
    return -np.sum(np.log(shape) - np.log(x) + s - 2 * np.logaddexp(0, s))


def _deviance_at_mean(model, x, Z, mean):
    """The deviance of the most likely parameters at which the mean at
    ``ROW`` is ``mean``: ``alpha`` solved from it, the shape (above 1) and
    the coefficient minimised over."""
    alpha, shape, coefficient = model.params

    def scale(shape, coefficient):
        return (
            mean
            / _loglogistic_mean(1.0, shape)
            * np.exp(coefficient * ROW[0, 0])
        )

    def nll(v):
        k = 1 + np.exp(v[0])
        return _nll(x, Z, scale(k, v[1]), k, v[1])

    best = min(
        (
            minimize(
                nll,
                [np.log(start), coefficient],
                method="Nelder-Mead",
                options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 4000},
            )
            for start in (0.02, 0.2, 0.6)
        ),
        key=lambda r: r.fun,
    )
    return 2 * (best.fun - _nll(x, Z, alpha, shape, coefficient))


@pytest.mark.parametrize("shape", [1.0001, 1.01, 1.2, 1.5, 1.9, 2.5, 6.0])
def test_the_mean_of_a_log_logistic_life_is_its_closed_form(heavy, shape):
    model = heavy[0]
    params = np.array([10.0, shape, 0.7])
    np.testing.assert_allclose(
        model._mean_at(ROW, params),
        _loglogistic_mean(10.0 * np.exp(-0.7 * 0.3), shape),
        rtol=1e-8,
    )


@pytest.mark.parametrize("shape", [1.0, 0.99, 0.5])
def test_the_mean_of_a_log_logistic_life_of_shape_1_or_less(heavy, shape):
    model = heavy[0]
    assert model._mean_at(ROW, np.array([10.0, shape, 0.7]))[0] == np.inf


@pytest.mark.parametrize(
    "name, params, mean",
    [
        ("LogNormal", (2.0, 2.2), np.exp(2.0 + 2.2**2 / 2)),
        ("LogNormal", (2.0, 6.0), np.exp(2.0 + 6.0**2 / 2)),
        ("Weibull", (10.0, 0.25), 10 * gamma(1 + 1 / 0.25)),
        ("Weibull", (10.0, 0.1), 10 * gamma(1 + 1 / 0.1)),
    ],
)
def test_the_mean_of_other_heavy_tails_is_its_closed_form(name, params, mean):
    x, Z = _regression_data(1.4)
    model = sp.AFT(getattr(sp, name)).fit(x, Z=Z)
    np.testing.assert_allclose(
        model._mean_at(ROW, np.array([*params, 0.7])),
        mean * np.exp(-0.7 * 0.3),
        rtol=1e-8,
    )


def test_a_tail_that_only_levels_off_is_infinite_and_a_plateau_is_not():
    def integral(sf):
        with np.errstate(all="ignore"):
            return integrate_to_infinity(sf, 0.0, 1.0, 1e-10, settled=0.0)

    # a cured fraction; and one approached as slowly as t ** -0.05
    assert integral(lambda t: 0.3 + 0.7 * np.exp(-t))[1] is not None
    assert integral(lambda t: 0.3 + 0.7 * (1 + t) ** -0.05)[1] is not None
    # a survival of 0.3 that falls in the end, at a time of 1e12
    value, tail = integral(
        lambda t: 0.3 * np.exp(-1e-12 * t) + 0.7 * np.exp(-t)
    )
    assert tail is None
    np.testing.assert_allclose(value, 0.3e12 + 0.7, rtol=1e-9)


@pytest.mark.parametrize("family", ["AFT", "PH", "PO"])
def test_the_bounds_are_finite_where_the_mean_is(family):
    x, Z = _regression_data(1.4)
    model = getattr(sp, family)(sp.LogLogistic).fit(x, Z=Z)
    alpha, shape, coefficient = model.params
    factor = np.exp(coefficient * ROW[0, 0])

    def sf(t):
        if family == "AFT":
            return 1 / (1 + (t * factor / alpha) ** shape)
        odds = (t / alpha) ** shape
        if family == "PO":
            # (the covariates multiply the odds of survival)
            return 1 / (1 + odds / factor)
        return (1 + odds) ** -factor

    # (the tail from 1e3 on, where t = 1e3 / u)
    mean = (
        quad(sf, 0, 1e3, epsabs=0, epsrel=1e-11, limit=500)[0]
        + quad(
            lambda u: 1e3 / u**2 * sf(1e3 / u),
            0,
            1,
            epsabs=0,
            epsrel=1e-9,
            limit=500,
        )[0]
    )
    wald = no_warnings(model.mean_cb, ROW)
    # the Wald bound is symmetric on the log of the mean
    np.testing.assert_allclose(np.sqrt(np.prod(wald)), mean, rtol=1e-6)
    lr = no_warnings(model.mean_cb, ROW, method="lr")
    assert 0.5 * mean < lr[0] < mean < lr[1] < 4 * mean


@pytest.mark.parametrize("alpha_ci", [0.05, 0.2])
def test_the_lr_bounds_are_where_the_profile_deviance_is_chi2(heavy, alpha_ci):
    model, x, Z = heavy
    for bound in no_warnings(
        model.mean_cb, ROW, alpha_ci=alpha_ci, method="lr"
    ):
        np.testing.assert_allclose(
            _deviance_at_mean(model, x, Z, bound),
            chi2.ppf(1 - alpha_ci, 1),
            rtol=1e-4,
        )


def test_an_infinite_mean_at_the_estimate_has_a_finite_lower_lr_bound(
    infinite,
):
    model, x, Z = infinite
    lower, upper = no_warnings(model.mean_cb, ROW, method="lr")
    assert upper == np.inf
    np.testing.assert_allclose(
        _deviance_at_mean(model, x, Z, lower), chi2.ppf(0.95, 1), rtol=1e-4
    )
    # one-sided: the 5% bound is an end of the 90% interval
    one_sided = model.mean_cb(ROW, method="lr", bound="lower")
    interval = model.mean_cb(ROW, method="lr", alpha_ci=0.1)
    np.testing.assert_allclose(one_sided, interval[0], rtol=1e-6)
    assert model.mean_cb(ROW, method="lr", bound="upper") == np.inf


def test_the_lr_bounds_are_infinite_where_no_shape_above_1_is_allowed():
    x, Z = _regression_data(0.6, seed=2)
    model = sp.AFT(sp.LogLogistic).fit(x, Z=Z)
    alpha, shape, coefficient = model.params
    # the least deviance at a shape of 1, below which no mean is finite
    at_one = minimize(
        lambda v: _nll(x, Z, np.exp(v[0]), 1.0, v[1]),
        [np.log(alpha), coefficient],
        method="Nelder-Mead",
    )
    nll = _nll(x, Z, alpha, shape, coefficient)
    assert 2 * (at_one.fun - nll) > chi2.ppf(0.95, 1)
    bounds = no_warnings(model.mean_cb, ROW, method="lr")
    np.testing.assert_array_equal(bounds, [np.inf, np.inf])


def test_the_wald_bounds_of_an_infinite_mean_warn(infinite):
    model = infinite[0]
    with pytest.warns(UserWarning, match="infinite at the estimate") as seen:
        bounds = model.mean_cb([[0.3], [-1.0]])
    assert len(seen) == 1
    assert "[0, 1]" in str(seen[0].message)
    assert "'lr' or 'bootstrap'" in str(seen[0].message)
    np.testing.assert_array_equal(bounds, np.full((2, 2), np.inf))


def test_the_bootstrap_of_an_infinite_mean_has_a_finite_lower_bound(infinite):
    model = infinite[0]
    lower, upper = no_warnings(
        model.mean_cb, ROW, method="bootstrap", n_boot=60, random_state=1
    )
    lr = model.mean_cb(ROW, method="lr")[0]
    assert 0.6 * lr < lower < 1.7 * lr
    assert upper == np.inf


def test_a_cured_fraction_has_infinite_bounds_and_no_warning():
    rng = np.random.default_rng(5)
    lives = np.where(rng.random(150) < 0.3, np.inf, 5 * rng.weibull(1.5, 150))
    ends = rng.uniform(5, 20, 150)
    Z = rng.binomial(1, 0.5, (150, 1)).astype(float)
    model = sp.MixtureCure(sp.Weibull).fit(
        np.minimum(lives, ends), Z, c=(lives > ends).astype(int)
    )
    for method in ("wald", "lr"):
        bounds = no_warnings(model.mean_cb, [1.0], method=method)
        np.testing.assert_array_equal(bounds, [np.inf, np.inf])


@pytest.mark.parametrize("loc", [-4.0, -0.5, 1.0])
@pytest.mark.parametrize("family", ["PH", "PO"])
def test_a_whole_line_baseline_with_its_median_near_0_or_below(family, loc):
    rng = np.random.default_rng(3)
    Z = rng.normal(0, 1, (60, 1))
    x = rng.normal(loc, 3, 60) + 0.8 * Z[:, 0]
    model = getattr(sp, "Normal" + family).fit(x, Z=Z)
    mu, sigma, coefficient = model.params
    factor = np.exp(coefficient * ROW[0, 0])

    def sf(t):
        s = norm.sf(t, mu, sigma)
        if family == "PH":
            return s**factor
        return factor * s / (factor * s + 1 - s)

    far = (mu - 12 * sigma, mu + 12 * sigma)
    mean = far[0] + quad(sf, *far, epsabs=1e-12, limit=500)[0]
    wald = no_warnings(model.mean_cb, ROW)
    # the Wald bound is symmetric on the mean itself
    np.testing.assert_allclose(np.mean(wald), mean, atol=1e-6)
    lr = no_warnings(model.mean_cb, ROW, method="lr")
    boot = model.mean_cb(ROW, method="bootstrap", n_boot=60, random_state=1)
    width = wald[1] - wald[0]
    assert 0.9 < width < 2.2
    np.testing.assert_allclose(lr, wald, atol=0.1 * width)
    np.testing.assert_allclose(boot, wald, atol=0.6 * width)


def test_more_than_half_of_the_units_failed_at_0():
    rng = np.random.default_rng(4)
    n = 150
    Z = rng.binomial(1, 0.5, (n, 1)).astype(float)
    x = 10 * rng.weibull(2.0, n) * np.exp(-0.3 * Z[:, 0])
    x[rng.random(n) < 0.6] = 0.0
    model = sp.ZeroInflated(sp.Weibull).fit(x, Z)
    assert model.sf(0.0, [1.0]) < 0.5
    mean = quad(lambda t: float(model.sf(t, [1.0])), 0, 200, limit=500)[0]
    wald = no_warnings(model.mean_cb, [1.0])
    np.testing.assert_allclose(np.sqrt(np.prod(wald)), mean, rtol=1e-6)
    lr = no_warnings(model.mean_cb, [1.0], method="lr")
    np.testing.assert_allclose(np.log(lr), np.log(wald), atol=0.05)


def test_a_row_alone_and_among_others_has_the_same_bounds(heavy):
    # (a row alone, and one whose tail is as heavy, is integrated on its
    # own; the others share one quadrature)
    x, Z = _regression_data(3.0)
    rows = np.array([[0.3], [-1.0], [1.2]])
    for model in (heavy[0], sp.PH(sp.LogLogistic).fit(x, Z=Z)):
        together = model.mean_cb(rows)
        for row, bounds in zip(rows, together):
            np.testing.assert_allclose(model.mean_cb(row), bounds, rtol=1e-7)


def test_a_mean_along_a_path_of_a_heavy_tailed_life(heavy, infinite):
    model = heavy[0]
    alpha, shape, coefficient = model.params
    path = sp.StepSchedule.from_changepoints([0.0, 5.0], [0.3, 0.3])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mean = model.mean_tvc(path)
    np.testing.assert_allclose(
        mean,
        _loglogistic_mean(alpha * np.exp(-0.3 * coefficient), shape),
        rtol=1e-8,
    )
    with pytest.warns(UserWarning, match="falls no faster than 1 / t") as seen:
        assert infinite[0].mean_tvc(path) == np.inf
    assert len(seen) == 1


# -- the typical life that scales the integral --------------------------------


def _two_hundred_halvings(model, rows, params, start):
    """The median by the 200 halvings that every row was given."""
    lo, hi = np.full(len(rows), -50.0), np.full(len(rows), 50.0)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        above = model.model.Hf(start + np.exp(mid), rows, *params) >= np.log(2)
        hi = np.where(above, mid, hi)
        lo = np.where(above, lo, mid)
    return np.exp(0.5 * (lo + hi))


@pytest.mark.parametrize(
    "alpha, shape, most",
    [
        (10.0, 1.5, 65),
        (1e-9, 1.5, 65),
        (1e60, 1.5, 65),  # past the bracket's upper end
        (1e-60, 1.5, 65),  # past its lower end
        (10.0, np.nan, 65),
        (np.log(2) ** -0.5, 2.0, 200),  # a median of 1: a bracket about 0
    ],
)
def test_the_median_stops_where_its_bracket_closes(
    monkeypatch, alpha, shape, most
):
    # to the last bit, and in the calls that takes: 200 were made
    model = sp.WeibullPH.fit([1.0, 2.0, 3.0, 4.0], Z=[0, 1, 0, 1])
    params = np.array([alpha, shape, 0.5])
    for rows in (np.array([[0.0]]), np.array([[0.0], [2.0], [-9.0]])):
        with np.errstate(all="ignore"):
            want = _two_hundred_halvings(model, rows, params, 0.0)
        asked = []
        Hf = type(model.model).Hf

        def counted(self, *args):
            asked.append(1)
            return Hf(self, *args)

        with monkeypatch.context() as patched, np.errstate(all="ignore"):
            patched.setattr(type(model.model), "Hf", counted)
            got = model._mean_scale(rows, params, 0.0)
        np.testing.assert_array_equal(got, want)
        assert 0 < len(asked) <= most


def test_the_spline_asks_for_its_slope_only_where_it_is_used(monkeypatch):
    from surpyval.univariate.regression import royston_parmar_regression

    x, Z = _regression_data(1.4)
    x_at = np.array([1.0, 5.0, 40.0])
    for name in ("RoystonParmarPH", "RoystonParmarPO"):
        baseline = getattr(sp, name).fit(x, Z=Z).distribution
        gamma_ = np.linspace(-1.0, 0.5, baseline.k)
        eta = baseline._eta_and_slope(x_at, gamma_)[0]
        with monkeypatch.context() as patched:
            patched.delattr(royston_parmar_regression, "rcs_deriv")
            np.testing.assert_array_equal(baseline._eta(x_at, gamma_), eta)
            for f in ("Hf", "sf", "ff", "log_sf", "log_ff"):
                getattr(baseline, f)(x_at, *gamma_)
