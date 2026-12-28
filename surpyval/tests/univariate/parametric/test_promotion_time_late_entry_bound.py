"""The likelihood-ratio bounds on the shape of ``PromotionTime(Weibull)``
with late entry, beside the profile worked out directly.

The likelihood is level where theta and alpha grow together, and the search
over the two runs far out along it. The walk to a bound stopped there, and
the bound was given as infinite, or 0, for one that is finite."""

import sys
import warnings

import numpy as np
import pytest
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import chi2

import surpyval as sp
from surpyval._likelihood_ratio import precision

needs_mpmath = pytest.mark.skipif(
    not precision.available(),
    reason="mpmath is not installed (pip install surpyval[precision])",
)

SAMPLES = {
    "five": (
        [0.84, 6.01, 5.31, 1.66, 7.04],
        [0.1, 0.0, 1.5, 1.3, 1.1],
    ),
    "eight": (
        [5.06, 0.73, 6.33, 2.52, 3.17, 0.35, 8.8, 4.1],
        [2.2, 0.1, 0.0, 1.9, 0.4, 0.0, 3.6, 0.0],
    ),
}


def _least(beta, x, tl):
    """The least negative log-likelihood at a shape ``beta``: with ``z =
    alpha ** -beta`` and ``L = theta z``, the hazard is ``L beta x ** (beta -
    1) exp(-z x ** beta)``, and the best ``L`` is the failures over what
    their hazards sum to per unit of it, which leaves ``z`` to search."""
    n, a, b = x.size, tl**beta, x**beta

    def at(log_z):
        z = np.exp(log_z)
        total = np.sum(np.exp(-z * a) * -np.expm1(-z * (b - a)) / z)
        rest = np.log(beta) + (beta - 1) * np.log(x) - z * b
        return float(-(n * np.log(n / total) - n + np.sum(rest)))

    # (from as good as the plain Weibull, z = 0, on)
    grid = -beta * np.mean(np.log(x)) + np.linspace(-20, 4, 97)
    values = [at(v) for v in grid]
    k = int(np.argmin(values))
    around = (grid[max(k - 1, 0)], grid[min(k + 1, 96)])
    found = minimize_scalar(
        at, bounds=around, method="bounded", options={"xatol": 1e-10}
    )
    return min(found.fun, values[k])


def _bounds(x, tl, level):
    """The ends of the likelihood-ratio interval on ``beta``."""

    def profile(log_beta):
        return _least(np.exp(log_beta), x, tl)

    grid = np.linspace(np.log(0.05), np.log(30), 130)
    values = np.array([profile(v) for v in grid])
    k = int(np.argmin(values))
    top = minimize_scalar(
        profile,
        bounds=(grid[k - 1], grid[k + 1]),
        method="bounded",
        options={"xatol": 1e-8},
    ).fun
    most = top + chi2.ppf(level, 1) / 2
    ends = []
    for step in (-1, 1):
        j = k
        while values[j] <= most:
            j += step
        end = brentq(lambda v: profile(v) - most, grid[j - step], grid[j])
        ends.append(np.exp(end))
    return ends


@needs_mpmath
@pytest.mark.parametrize("name", SAMPLES)
def test_both_ends_are_those_of_the_profile(name):
    x, tl = (np.array(v) for v in SAMPLES[name])
    model = sp.PromotionTime(sp.Weibull).fit(x, tl=tl)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = model.param_cb("beta", alpha_ci=0.1, method="lr")
    np.testing.assert_allclose(got, _bounds(x, tl, 0.9), rtol=1e-3)


@needs_mpmath
@pytest.mark.parametrize(
    "name, params",
    [
        ("Weibull", [10.0, 2.0]),
        ("Gamma", [2.0, 0.3]),
    ],
)
def test_the_functions_at_50_digits_are_its_own(name, params):
    law = sp.PromotionTime(getattr(sp, name))
    params = [*params, 0.7]
    for x in (0.5, 3.0, 40.0):
        for function in ("log_df", "log_sf", "log_ff"):
            exact = getattr(law, "_mp_" + function)(x, *params)
            plain = getattr(law, function)(np.array([x]), *params)[0]
            assert float(exact) == pytest.approx(plain, rel=1e-12)


@needs_mpmath
@pytest.mark.parametrize("offset", [False, True])
def test_they_are_used_with_late_entry_only(offset):
    x = np.array([2.1, 3.4, 4.0, 5.2, 6.6, 7.1, 9.8, 30.0, 30.0, 30.0])
    c = (x == 30).astype(int)
    law = sp.PromotionTime(sp.Weibull)
    for tl, late in ((x / 3, True), (0.0, False), (None, False)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = law.fit(x, c=c, tl=tl, offset=offset)
        searches = model._lr_searches()
        searches = searches._lr_extended() or searches
        assert (searches._lr_problem().mp_neg_ll() is not None) == late


def test_without_mpmath_it_is_fitted_and_the_open_end_said(monkeypatch):
    monkeypatch.setitem(sys.modules, "mpmath", None)
    x, tl = SAMPLES["five"]
    model = sp.PromotionTime(sp.Weibull).fit(x, tl=tl)
    with pytest.warns(RuntimeWarning, match="Install mpmath"):
        got = model.param_cb("beta", alpha_ci=0.05, bound="upper", method="lr")
    assert got[0] == np.inf
