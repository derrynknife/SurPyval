"""The slopes of a Weibull's log-likelihood at a scale whose square no double
holds, as the baseline at Z = 0 of a regression on a date has."""

import autograd.numpy as anp
import numpy as np
import pytest
from autograd import grad

import surpyval as sp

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
