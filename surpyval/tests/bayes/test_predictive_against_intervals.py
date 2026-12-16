"""What a credible interval of ``sf`` holds, for the Bayesian
zero-inflated, Royston-Parmar and frailty fits on their conformance
fixtures.

A Bayesian fit's ``sf`` is the posterior predictive, the *mean* of the
draws' survival; a credible interval's ends are *quantiles* of it. Where
the draws' survival is very skewed (far in the tail, or before the data
for a spline), the mean is outside a one-sided 80% bound, so the
conformance property that every bound holds the estimate
(``test_bounds_contain_the_estimate``) does not hold for these three
cases:

- ``WeibullZeroInflated[bayes]``, at the last query time: the
  predictive ``sf`` is 5.50e-5 against a one-sided upper 80% bound of
  2.65e-5;
- ``RoystonParmar[bayes]``, at t = 0.5, before the first failure
  (2.41): the predictive ``sf`` is 0.99619 against a one-sided lower 80%
  bound of 0.99655 (the log cumulative hazard's posterior standard
  deviation there is 2.93; the exact grid posterior gives 0.99623);
- ``WeibullFrailty[bayes]``, at the last query time: the predictive
  ``sf`` is 0.00578 against a one-sided upper 80% bound of 0.00501.

What that property stands for is checked here instead, at every query
time of each fixture: each one-sided 80% and 90% bound and each
two-sided interval holds the posterior *median* of ``sf``, and the
two-sided 80% interval holds the predictive mean (it does at every
query time of the three fixtures).
"""

import warnings

import numpy as np
import pytest

from surpyval.tests.conformance.registry import CASES

NAMES = (
    "WeibullZeroInflated[bayes]",
    "RoystonParmar[bayes]",
    "WeibullFrailty[bayes]",
)


@pytest.fixture(scope="module", params=NAMES)
def fitted(request):
    case = {c.name: c for c in CASES}[request.param]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = case.fit(case.data())
    x = np.asarray(case.x, dtype=float)
    Z = getattr(case, "Z", None)
    args = (x,) if Z is None else (x, np.asarray(Z, dtype=float))
    return request.param, model, args


def test_every_bound_holds_the_posterior_median(fitted):
    name, model, args = fitted
    median = np.asarray(model.cri(*args, alpha_ci=0.5, bound="lower"))
    for alpha in (0.2, 0.1):
        lower = np.asarray(model.cri(*args, alpha_ci=alpha, bound="lower"))
        upper = np.asarray(model.cri(*args, alpha_ci=alpha, bound="upper"))
        two = np.asarray(model.cri(*args, alpha_ci=alpha))
        assert np.all(lower <= median), (name, alpha)
        assert np.all(median <= upper), (name, alpha)
        assert np.all(two[..., 0] <= median), (name, alpha)
        assert np.all(median <= two[..., 1]), (name, alpha)
        assert np.all((two >= 0) & (two <= 1)), (name, alpha)


def test_the_two_sided_interval_holds_the_predictive(fitted):
    name, model, args = fitted
    sf = np.asarray(model.sf(*args))
    two = np.asarray(model.cri(*args, alpha_ci=0.2))
    assert np.all(two[..., 0] <= sf), name
    assert np.all(sf <= two[..., 1]), name


def test_where_a_one_sided_bound_does_not_hold_the_predictive(fitted):
    """The numbers of the module's description, as they are."""
    name, model, args = fitted
    sf = np.asarray(model.sf(*args))
    if name.startswith("RoystonParmar"):
        lower = np.asarray(model.cri(*args, alpha_ci=0.2, bound="lower"))
        assert args[0][0] == 0.5
        assert sf[0] == pytest.approx(0.99619, abs=2e-5)
        assert lower[0] == pytest.approx(0.99655, abs=2e-5)
        assert np.all(lower[1:] <= sf[1:])
    else:
        upper = np.asarray(model.cri(*args, alpha_ci=0.2, bound="upper"))
        want = (
            (5.50e-5, 2.65e-5)
            if name.startswith("WeibullZeroInflated")
            else (5.78e-3, 5.01e-3)
        )
        assert sf[-1] == pytest.approx(want[0], rel=0.02)
        assert upper[-1] == pytest.approx(want[1], rel=0.02)
        assert np.all(sf[:-1] <= upper[:-1])
