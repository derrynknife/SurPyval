"""The slopes of a Weibull's log-likelihood at a scale whose square no double
holds, as the baseline at Z = 0 of a regression on a date has."""

import autograd.numpy as anp
import numpy as np
import pytest
from autograd import grad, hessian

import surpyval as sp
from surpyval.univariate.parametric.distributions._stable import (
    log_ratio,
    ratio_power,
)

mpmath = pytest.importorskip("mpmath")

X = np.array([31.0, 48.0, 66.0, 91.0, 140.0])


def _exact(name, x, log_alpha, beta):
    """The log density or log probability, with ``t = (x / alpha)^beta``."""
    log_t = beta * (mpmath.log(mpmath.mpf(x)) - log_alpha)
    t = mpmath.exp(log_t)
    if name == "log_df":
        return mpmath.log(beta) - mpmath.log(mpmath.mpf(x)) + log_t - t
    if name == "log_sf":
        return -t
    return mpmath.log(-mpmath.expm1(-t))


@pytest.mark.parametrize("name", ["log_df", "log_sf", "log_ff", "Hf"])
@pytest.mark.parametrize("log_alpha", [-400.0, -370.0, -340.0, 3.0, 400.0])
def test_the_slope_in_the_scale_has_its_digits(name, log_alpha):
    # At -370 (a scale of 1e-161) that of ``log_sf`` was a fifth out
    beta = 0.0137 if log_alpha < 0 else 0.05
    f = getattr(sp.Weibull, name)

    def total(u):
        return anp.sum(f(X, anp.exp(u[0]), anp.exp(u[1])))

    got = grad(total)(np.array([log_alpha, np.log(beta)]))
    with mpmath.workdps(400):
        sign = -1 if name == "Hf" else 1
        inner = "log_sf" if name == "Hf" else name

        def exact(u, v):
            return sign * mpmath.fsum(
                _exact(inner, float(x), u, mpmath.exp(v)) for x in X
            )

        at = (mpmath.mpf(log_alpha), mpmath.log(mpmath.mpf(beta)))
        slopes = [mpmath.diff(exact, at, n) for n in ((1, 0), (0, 1))]
    np.testing.assert_allclose(got, [float(v) for v in slopes], rtol=1e-9)


def test_ordinary_scales_are_as_they_were():
    for alpha, beta in ((10.0, 2.0), (1e-3, 0.7), (1e9, 3.0)):
        assert (
            sp.Weibull.log_sf(X, alpha, beta).tolist()
            == (-((X / alpha) ** beta)).tolist()
        )


#: A scale that the search met on 131 late entries with a hazard ratio of 0.3,
#: where ``43.4 / alpha`` is more than the largest double
FAR = (1.494452102565073e-307, 0.007742032470626186)


@pytest.mark.parametrize("ages", [[5.0, 43.4], [0.0, 5.0, 43.4]])
def test_an_age_over_the_scale_that_no_double_holds(ages):
    """The survival at 43.4 was 0 and its log -inf; with an age of 0 beside
    it, every function was still so."""
    x = np.array(ages)
    alpha, beta = (mpmath.mpf(v) for v in FAR)
    with mpmath.workdps(50):
        t = [(mpmath.mpf(v) / alpha) ** beta for v in ages if v]
        t = [mpmath.mpf(0)] * (len(ages) - len(t)) + t
        expected = {
            "sf": [mpmath.exp(-v) for v in t],
            "ff": [-mpmath.expm1(-v) for v in t],
            "Hf": t,
            "log_sf": [-v for v in t],
            "hf": [beta / v * w if v else mpmath.inf for v, w in zip(ages, t)],
        }
        expected["df"] = [
            h * s for h, s in zip(expected["hf"], expected["sf"])
        ]
    for name, values in expected.items():
        np.testing.assert_allclose(
            getattr(sp.Weibull, name)(x, *FAR),
            [float(v) for v in values],
            rtol=1e-12,
            err_msg=name,
        )


def test_the_slope_beside_an_age_of_0():
    """An age of 0 has a survival of 1 whatever the parameters are."""

    def total(u, x):
        return anp.sum(sp.Weibull.log_sf(x, u[0], u[1]))

    at = np.array([1e-200, 0.05])
    alone = grad(total)(at, X)
    assert np.isfinite(alone).all() and (alone != 0).all()
    assert grad(total)(at, np.r_[0.0, X]).tolist() == alone.tolist()


def test_the_other_functions_at_ordinary_scales_are_as_they_were():
    for alpha, beta in ((10.0, 2.0), (1e-3, 0.7), (1e9, 3.0)):
        t = (X / alpha) ** beta
        power = (X / alpha) ** (beta - 1)
        assert sp.Weibull.sf(X, alpha, beta).tolist() == np.exp(-t).tolist()
        assert sp.Weibull.ff(X, alpha, beta).tolist() == (
            (-np.expm1(-t)).tolist()
        )
        assert sp.Weibull.hf(X, alpha, beta).tolist() == (
            (beta / alpha * power).tolist()
        )


@pytest.mark.parametrize(
    "log_alpha", [-346.0, -186.0, 7.0, 180.0, 209.0, 500.0]
)
@pytest.mark.parametrize("name", ["Weibull", "LogLogistic"])
def test_second_slopes_at_any_scale(name, log_alpha):
    """In the log of the scale: that of log(x / alpha) is 0. It was +-1 from
    an alpha of 1e77 on, as autograd's divides by alpha^4 (#2532)."""
    x, beta = 24.58, 0.0242 if log_alpha < 0 else 0.7
    law = getattr(sp, name)
    at = np.array([log_alpha, beta])
    z = beta * (np.log(x) - log_alpha)
    if name == "Weibull":
        H = np.exp(z)
        # (d/dz of log F, twice)
        first = H / np.expm1(min(H, 700.0))
        second = first * (1.0 - H - first)
        exact = {"log_sf": -H, "log_df": -H, "log_ff": second}
    else:
        F = 1.0 / (1.0 + np.exp(-z))
        bend = -F * (1.0 - F)
        exact = {"log_sf": bend, "log_df": 2.0 * bend, "log_ff": bend}
    for function, value in exact.items():

        def of(u, function=function):
            return getattr(law, function)(np.array([x]), anp.exp(u[0]), u[1])[
                0
            ]

        with np.errstate(all="ignore"):
            got = hessian(of)(at)[0, 0]
        np.testing.assert_allclose(got, beta**2 * value, rtol=1e-9, atol=1e-14)


@pytest.mark.parametrize("scale", [1e-75, 1e75])
@pytest.mark.parametrize("hair", [1 - 1e-9, 1 + 1e-9])
@pytest.mark.parametrize("ratio", [1.0 + 1e-3, 3.0, 1e-4, 1e5])
def test_the_slopes_where_the_log_takes_over(scale, hair, ratio):
    """``log_ratio`` and ``ratio_power`` a hair to each side of where they go
    by the log of the scale, at ages near it and far from it."""
    scale, power = scale * hair, 1.7
    x = np.array([scale * ratio])
    r = np.log(x[0] / scale)
    p = np.exp(power * r)
    # (the derivatives in the log of the scale)
    for of, first, second in (
        (lambda u: log_ratio(x, anp.exp(u[0]))[0], -1.0, 0.0),
        (
            lambda u: ratio_power(x, anp.exp(u[0]), power)[0],
            -power * p,
            power**2 * p,
        ),
    ):
        at = np.array([np.log(scale)])
        np.testing.assert_allclose(grad(of)(at)[0], first, rtol=1e-9)
        np.testing.assert_allclose(
            hessian(of)(at)[0, 0], second, rtol=1e-8, atol=1e-12
        )


def test_ordinary_scales_keep_every_bit():
    """Their slopes too: the formulas are the plain ones between 1e-75 and
    1e75."""
    r = np.random.default_rng(4)
    for log_alpha in np.r_[r.uniform(-172, 172, 40)]:
        alpha, power = float(np.exp(log_alpha)), float(r.uniform(0.3, 4))
        x = alpha * np.exp(r.normal(size=5))
        for ours, plain in (
            (
                lambda a: anp.sum(log_ratio(x, a)),
                lambda a: anp.sum(anp.log(x / a)),
            ),
            (
                lambda a: anp.sum(ratio_power(x, a, power)),
                lambda a: anp.sum((x / a) ** power),
            ),
        ):
            assert ours(alpha) == plain(alpha)
            assert grad(ours)(alpha) == grad(plain)(alpha)
