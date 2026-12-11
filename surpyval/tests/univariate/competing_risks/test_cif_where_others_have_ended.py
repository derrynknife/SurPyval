"""The cumulative incidence of a cause whose mass lies where the other
causes have ended (#1766): the integrand on the probability scale,
prod_j S_j(F_k^-1(p)), is exactly 0 in double precision from some p below
F_k(t), and the integral used to find only zeros there and return 0.

The reference is mpmath's quadrature, at 40 digits, of the incidence on
the time scale, int_0^t f_k(s) prod_j S_j(s) ds: a different formula and
a different integrator."""

import warnings

import mpmath as mp
import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.competing_risks import ParametricCompetingRisks

# The integrator's own target is 1e-11 relative (epsrel); these agree to
# about 2e-14.
RTOL = 1e-11


def _weibull_f(a, b):
    return lambda x: (b / a) * (x / a) ** (b - 1) * mp.exp(-((x / a) ** b))


def _weibull_S(a, b):
    return lambda x: mp.exp(-((x / a) ** b))


def _uniform_S(a, b):
    return lambda x: (
        mp.mpf(1) if x <= a else mp.mpf(0) if x >= b else (b - x) / (b - a)
    )


def _gumbel_S(mu, sigma):
    return lambda x: mp.exp(-mp.exp((x - mu) / sigma))


# (cause k, the other cause, k's density and the other's survival for
# mpmath, the points where the reference integrand changes fastest, the
# times)
CASES = {
    # The example of #1766: cif(100) was 0, cif(5) about 1e-6.
    "issue": (
        sp.Weibull.from_params([100.0, 3.0]),
        sp.Weibull.from_params([1.0, 3.0]),
        _weibull_f(100, 3),
        _weibull_S(1, 3),
        [1, 2, 3, 5],
        [1.0, 5.0, 10.0, 100.0, 1e4],
    ),
    "further apart": (
        sp.Weibull.from_params([1e4, 3.0]),
        sp.Weibull.from_params([1.0, 3.0]),
        _weibull_f(1e4, 3),
        _weibull_S(1, 3),
        [1, 2, 3, 5],
        [1.0, 5.0, 100.0, 1e4, 1e6],
    ),
    # The other cause's support ends (at 6).
    "bounded": (
        sp.Weibull.from_params([10.0, 1.5]),
        sp.Uniform.from_params([0.5, 6.0]),
        _weibull_f(10, 1.5),
        _uniform_S(0.5, 6),
        [0.5, 6],
        [1.0, 3.0, 6.0, 50.0],
    ),
    # The other cause's survival falls double-exponentially.
    "gumbel": (
        sp.Weibull.from_params([50.0, 2.0]),
        sp.Gumbel.from_params([2.0, 1.0]),
        _weibull_f(50, 2),
        _gumbel_S(2, 1),
        [2, 5, 10],
        [1.0, 3.0, 10.0, 100.0],
    ),
}


def _reference(f, S, points, t):
    mp.mp.dps = 40
    edges = [0] + [p for p in points if p < t] + [t]
    return float(mp.quad(lambda x: f(x) * S(x), edges))


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_incidence_matches_mpmath(name):
    k, other, f, S, points, times = CASES[name]
    model = ParametricCompetingRisks.from_fitted({"k": k, "o": other})
    want = np.array([_reference(f, S, points, t) for t in times])
    assert np.all(want > 0)
    # one time at a time (each step of a likelihood-ratio search), and
    # all at once
    one = np.array([model.cif(t, "k") for t in times])
    np.testing.assert_allclose(one, want, rtol=RTOL, atol=0)
    np.testing.assert_allclose(
        model.cif(np.array(times), "k"), want, rtol=RTOL, atol=0
    )


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_incidence_does_not_fall_in_t(name):
    # Non-decreasing, to the integrator's relative accuracy: on a plateau
    # two times' values can differ in their last digit.
    k, other = CASES[name][:2]
    model = ParametricCompetingRisks.from_fitted({"k": k, "o": other})
    t = np.geomspace(0.05, 1e6, 120)
    for values in (
        np.array([model.cif(v, "k") for v in t]),
        model.cif(t, "k"),
    ):
        assert np.all(values > 0)
        assert np.all(np.diff(values) >= -RTOL * values[1:])


def test_the_other_cause_and_the_all_cause_sum_still_add_up():
    # The causes' incidences sum to the all-cause ff.
    k, other = CASES["issue"][:2]
    model = ParametricCompetingRisks.from_fitted({"k": k, "o": other})
    t = np.array([0.5, 1.0, 3.0, 100.0])
    total = model.cif(t, "k") + model.cif(t, "o")
    np.testing.assert_allclose(total, model.ff(t), rtol=RTOL)


def test_no_warning():
    k, other = CASES["issue"][:2]
    model = ParametricCompetingRisks.from_fitted({"k": k, "o": other})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.cif(100.0, "k")
        model.cif(np.array([1.0, 100.0]), "k")
