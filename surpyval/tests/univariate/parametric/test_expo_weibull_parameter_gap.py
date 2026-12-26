"""An ExpoWeibull's interval on a parameter ends at the first value that the
level rejects (#2091).

Near its power law the family can have a second range of values that the
level allows. The walk out from the estimate goes in steps, and stepped over
the values between: on 15 lives the 80% lower bound on ``mu`` was 0 for
0.0631, and the upper one on ``alpha`` 21.60 for 19.81, in silence.

The profile is worked out here by a likelihood and a search of the test's
own.
"""

import re
import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import chi2

import surpyval as sp

X = [0.174, 1.213, 1.447, 1.477, 2.158, 3.753, 4.05, 4.095, 5.482, 7.322]
X += [7.392, 9.968, 12.694, 13.84, 20.352]
CRIT = chi2.ppf(0.8, 1)
#: Each parameter: the side, what the walk gave, the end, and a value
#: between it and the second range
CASES = {
    "alpha": (1, 21.60070688, 19.808796, 20.0),
    "beta": (1, 9.67092569, 9.670926, 14.0),
    "mu": (0, 0.0, 0.0631065, 0.042),
}


@pytest.fixture(scope="module")
def model():
    out = sp.ExpoWeibull.fit(X)
    assert out.maximum == "not proven"
    return out


def _bound(model, name, **ask):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = np.ravel(model.param_cb(name, method="lr", **ask))
    return out, [str(w.message) for w in caught]


def _drop(model, name, value):
    """The least drop with the parameter held at ``value``."""
    x = np.array(X)
    k = ["alpha", "beta", "mu"].index(name)

    def neg_ll(others):
        alpha, beta, mu = np.exp(np.insert(others, k, np.log(value)))
        log_z = beta * np.log(x / alpha)
        z = np.exp(log_z)
        log_g = np.where(log_z < -20, log_z, np.log(-np.expm1(-z)))
        ll = np.log(beta * mu / x) + log_z - z + (mu - 1) * log_g
        return -ll.sum() if np.isfinite(ll.sum()) else 1e9

    best = np.inf
    with np.errstate(all="ignore"):
        for start in ([20.5, 3, 0.2], [20.5, 14, 0.043], [20.4, 200, 3e-3]):
            at = np.delete(np.log(start), k)
            for _ in range(3):
                got = minimize(
                    neg_ll,
                    at,
                    method="Nelder-Mead",
                    options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 2000},
                )
                at = got.x
            best = min(best, got.fun)
    return 2 * (best - model.neg_ll())


@pytest.mark.parametrize("name", list(CASES))
def test_an_interval_ends_before_the_gap(model, name):
    side, was, end, between = CASES[name]
    found, said = _bound(model, name, alpha_ci=0.2)
    assert found[side] == pytest.approx(end, rel=1e-5)
    # The level is met at the end, and rejects the value past it
    assert _drop(model, name, found[side]) == pytest.approx(CRIT, abs=1e-4)
    assert _drop(model, name, between) > CRIT + 0.03
    if name == "beta":
        # (the walk stopped at the gap itself: as it was, with no warning)
        assert found[side] == pytest.approx(was, rel=1e-9) and not said
        return
    assert abs(found[side] - was) > 0.05
    # The one warning gives a value in the second range
    (text,) = said
    assert "also allows a separate range further out" in text
    call = re.search(r"bound_check\(.*?\]\)", text).group()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check = eval(f"model.{call}", {"model": model})
    assert check.status == ["agrees", "agrees", "inside, past the bound"]
    past = float(re.search(r"values=\[(.*?)\]", call).group(1))
    assert (past - between) * (1 if side else -1) > 0
    assert _drop(model, name, past) < CRIT - 0.05


def test_what_the_walk_said_of_an_end_that_is_moved_is_not_said():
    # In this unit of time the walk left mu's lower end open, and said that
    # "the edge of the space, 0.0, is returned for it", which it is not
    model = sp.ExpoWeibull.fit(np.array(X) * 1e6)
    found, said = _bound(model, "mu", alpha_ci=0.2)
    assert found[0] == pytest.approx(CASES["mu"][2], rel=1e-5)
    (text,) = said
    assert "also allows a separate range further out" in text
    # Of an end that stays, it is
    found, said = _bound(model, "mu", alpha_ci=0.1)
    assert found[0] == 0.0
    assert not any("separate range" in text for text in said)


def test_one_side_is_the_two_sided_one(model):
    both, _ = _bound(model, "mu", alpha_ci=0.2)
    lower, said = _bound(model, "mu", alpha_ci=0.1, bound="lower")
    assert lower[0] == both[0]
    assert len(said) == 1 and "bound='lower'" in said[0]
    upper, said = _bound(model, "mu", alpha_ci=0.1, bound="upper")
    assert upper[0] == both[1] and not said


def test_a_level_that_allows_the_values_between_has_no_gap(model):
    # The profile's peak between the fit and the law is 1.71
    found, _ = _bound(model, "mu", alpha_ci=0.1)
    assert found[0] == 0.0
    found, said = _bound(model, "alpha", alpha_ci=0.1)
    assert found[1] == pytest.approx(22.984147, rel=1e-6) and not said


def test_nothing_is_searched_where_the_level_allows_no_limit(monkeypatch):
    from surpyval.univariate.parametric.distributions import expo_weibull

    def never(*args):
        raise AssertionError("looked for a gap")

    monkeypatch.setattr(expo_weibull._NextToALimit, "gap", never)
    rng = np.random.default_rng(1)
    model = sp.ExpoWeibull.fit(np.round(10 * rng.weibull(1.5, 60), 3))
    for alpha_ci in (0.2, 0.05, 0.01):
        _, said = _bound(model, "alpha", alpha_ci=alpha_ci)
        assert not said


@pytest.mark.parametrize("name", ["alpha", "mu"])
def test_a_zero_inflated_fit_ends_before_the_gap_too(name):
    # The zeros say nothing of the lives' parameters: the interval is that
    # of the lives alone. It went over the gap in silence
    side, _, end, _ = CASES[name]
    model = sp.ExpoWeibull.fit([0.0, 0.0, 0.0, *X], zi=True)
    assert model.maximum == "not proven"
    found, (text,) = _bound(model, name, alpha_ci=0.2)
    assert found[side] == pytest.approx(end, rel=1e-5)
    call = re.search(r"bound_check\(.*?\]\)", text).group()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check = eval(f"model.{call}", {"model": model})
    assert check.status == ["agrees", "agrees", "inside, past the bound"]


def test_zeros_that_the_lives_likelihood_shares_are_not_left_out():
    # A life censored from the left can be a zero
    x, c = [0.0, 0.0, 1.0, *X], [0, 0, -1, *[0] * len(X)]
    model = sp.ExpoWeibull.fit(x, c=c, zi=True)
    assert model._lr_without_zeros() is None
    model = sp.ExpoWeibull.fit([0.0, *X], zi=True)
    assert model._lr_without_zeros() is not None
    assert sp.ExpoWeibull.fit(X)._lr_without_zeros() is None
