"""The second range of an ExpoWeibull's region, near its power law (#2091).

On few lives a level can allow the fit and the power law that the family
tends to, and none of the parameters between them. A bound on a function is
the end of the range of its values around the estimate: where the values
near the power law overlap that range, the bound goes to the end of both,
and where values between the two are rejected it stays, and says so.

The power law's own region is worked out here from its formula, and values
between from a likelihood of their own.
"""

import re
import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import chi2

import surpyval as sp
from surpyval.univariate.parametric._likelihood_ratio import _well_inside

#: The 15 lives of the issue
X = [0.174, 1.213, 1.447, 1.477, 2.158, 3.753, 4.05, 4.095, 5.482, 7.322]
X += [7.392, 9.968, 12.694, 13.84, 20.352]
CRIT = chi2.ppf(0.8, 1)
PAST = "inside, past the bound"


@pytest.fixture(scope="module")
def model():
    out = sp.ExpoWeibull.fit(X)
    assert out.maximum == "not proven"
    return out


def _said(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = np.ravel(call())
    return out, [str(w.message) for w in caught]


def _power_law_ends(model, p):
    """The ends of the quantile over the power law's region: with ``n``
    failures its likelihood is ``n log c - n c log b + (c - 1) sum log
    x``, at best at ``b`` the largest."""
    x = np.array(X)
    n, logs = x.size, np.log(x).sum()

    def drop(c, b):
        ll = n * np.log(c) - n * c * np.log(b) + (c - 1) * logs
        return 2 * (-ll - model.neg_ll())

    ends = []
    for side in (-1, 1):
        best = minimize(
            lambda v: -side * (v[1] + np.log(p) / np.exp(v[0])),
            [0.0, np.log(x.max()) + 0.01],
            method="SLSQP",
            bounds=[(None, None), (np.log(x.max()), None)],
            constraints=[
                {
                    "type": "ineq",
                    "fun": lambda v: CRIT - drop(np.exp(v[0]), np.exp(v[1])),
                }
            ],
            options={"ftol": 1e-13},
        )
        ends.append(np.exp(-side * best.fun))
    return ends


def _held_drop(model, t, p):
    """The least drop with ``F(t) = p``, over the members with ``beta``
    from 0.2 to 1e6, the likelihood written here."""
    x = np.array(X)

    def log_g(log_z):
        # log(1 - e^-z), from log z
        z = np.exp(log_z)
        near = np.where(z > 0.7, np.log1p(-np.exp(-z)), np.log(-np.expm1(-z)))
        return np.where(log_z < -20, log_z, near)

    def neg_ll(log_beta, log_mu):
        beta, mu = np.exp(log_beta), np.exp(log_mu)
        # log((t / alpha)**beta), from F(t) = p
        root = np.log(p) / mu
        at_t = root if root < -20 else np.log(-np.log(-np.expm1(root)))
        log_z = beta * np.log(x / t) + at_t
        g = log_g(log_z)
        ll = np.log(beta * mu / x) + mu * g - (g - log_z) - np.exp(log_z)
        return -ll.sum()

    best = np.inf
    with np.errstate(all="ignore"):
        for log_beta in np.linspace(np.log(0.2), np.log(1e6), 9):
            for power in (-1.0, 0.0, 1.0):
                got = minimize(
                    lambda v: np.nan_to_num(
                        neg_ll(v[0], v[1] - v[0]), nan=1e9
                    ),
                    [log_beta, power],
                    method="Nelder-Mead",
                    options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 2000},
                )
                best = min(best, got.fun)
    return 2 * (best - model.neg_ll())


@pytest.mark.parametrize("p, k", [(0.1, 0), (0.5, 1)])
def test_a_bound_goes_over_a_range_that_overlaps_its_own(model, p, k):
    # It was 0.207955 for the 10% life, and 7.30672 for the median
    was = {0.1: 0.207955, 0.5: 7.30672}[p]
    (low, high), said = _said(
        lambda: model.quantile_cb(p, alpha_ci=0.2, method="lr")
    )
    assert not said
    end = (low, high)[k]
    assert end == pytest.approx(_power_law_ends(model, p)[k], rel=1e-5)
    # No value between the two is rejected
    between = np.geomspace(was, end, 6)
    drops = [_held_drop(model, t, p) for t in between]
    assert max(drops[:-1]) < CRIT
    assert np.all(np.diff(drops) > 0)
    check = model.bound_check(p, on="quantile", alpha_ci=0.2)
    assert check.status == ["agrees", "agrees"], check


def test_one_side_and_several_values_are_the_same(model):
    (first, second), said = _said(
        lambda: model.quantile_cb(
            [0.1, 0.5], alpha_ci=0.1, method="lr", bound="lower"
        )
    )
    assert not said
    assert first == pytest.approx(_power_law_ends(model, 0.1)[0], rel=1e-5)
    # (the median's lower end is the estimate's own range's)
    assert second == pytest.approx(3.232103, rel=1e-5)


def test_a_range_past_a_gap_is_said_and_not_taken(model):
    # Between 2e-27 and 7.5e-7, sf(25) is rejected
    ask = dict(on="sf", alpha_ci=0.2, method="lr")
    (_, _, low, high), said = _said(lambda: model.cb([20.0, 25.0], **ask))
    assert low == pytest.approx(7.5438644e-07, rel=1e-5)
    (text,) = said
    assert "is the end of the range of values around the estimate" in text
    call = re.search(r"bound_check\(.*?\]\)", text).group()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check = eval(f"model.{call}", {"model": model})
        # (a value in the gap)
        inside = model.bound_check(25.0, on="sf", alpha_ci=0.2, values=1e-9)
    assert check.status == ["agrees", "agrees", PAST], check
    assert inside.drop[2] > CRIT
    ask = dict(on="Hf", alpha_ci=0.1, bound="upper", method="lr")
    (at_most,), said = _said(lambda: model.cb(25.0, **ask))
    assert at_most == pytest.approx(-np.log(low), rel=1e-9)
    assert len(said) == 1 and "bound='upper'" in said[0]


#: 21 lives; at 95% the level allows a power law that ends just past the last
LIVES = [3.037, 8.638, 6.162, 14.951, 10.553, 1.252, 5.785, 1.959, 20.079]
LIVES += [2.903, 3.657, 9.992, 4.466, 1.328, 10.061, 2.707, 12.013, 7.252]
LIVES += [22.543, 11.796, 8.404]


@pytest.mark.parametrize(
    "ask",
    [
        lambda m: m.cb(28.0, on="sf", method="lr"),
        lambda m: m.cb(28.0, on="Hf", method="lr"),
        lambda m: m.cb(23.67, on="ff", method="lr"),
        lambda m: m.cs_cb(3.626, 7.252, method="lr"),
    ],
    ids=["sf", "Hf", "ff", "cs_cb"],
)
def test_a_range_that_cannot_be_told_is_only_said_to_be_there(ask):
    # sf is 0 all over the second range (and ff 1, Hf infinite), which no
    # refit can hold: the warning said "from 0 to 0" and to check with
    # values=[0], "refit failed". A window's range was given as a
    # cumulative hazard for bounds on a survival
    model = sp.ExpoWeibull.fit(LIVES)
    assert model.maximum == "not proven"
    _, (text,) = _said(lambda: ask(model))
    assert text.endswith(
        "also allows a separate range further out, near a simpler model "
        "that the family tends to."
    )
    assert "bound_check" not in text


def test_the_range_told_is_one_that_can_be_checked():
    # Of two times, the second range is 0 at the later one only; and one
    # that runs to infinity is checked at its near end
    model = sp.ExpoWeibull.fit(X)
    ask = dict(on="sf", alpha_ci=0.2, method="lr")
    _, (text,) = _said(lambda: model.cb([30.5, 25.0], **ask))
    assert "on sf at 25 (one of 2 such ends)" in text
    assert "values=[0]" not in text
    _, (text,) = _said(lambda: model.cb(25.0, **{**ask, "on": "Hf"}))
    assert "to inf" in text and "values=[inf]" not in text


@pytest.mark.parametrize("on, t", [("Hf", 22.9939), ("hf", 23.67)])
def test_the_check_holds_a_value_well_inside(on, t):
    # It held the end of the range, where the refit stopped short of its
    # best: "not confirmed", with a drop of 6.6 for 3.84
    model = sp.ExpoWeibull.fit(LIVES)
    _, (text,) = _said(lambda: model.cb(t, on=on, method="lr"))
    call = re.search(r"bound_check\(.*?\]\)", text).group()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check = eval(f"model.{call}", {"model": model})
    assert check.status == ["agrees", "agrees", PAST], check


@pytest.mark.parametrize(
    "kind, near, far, value",
    [
        ("Hf", 9.0, np.inf, "18"),
        ("Hf", 4.0, 9.0, "6"),
        ("sf", 1e-4, 0.0, "1e-08"),
        ("sf", np.exp(-4), np.exp(-9), "0.00247875"),
        ("ff", 0.99, 1.0, "0.9999"),
        ("hf", 3.0, 0.0, "1.5"),
        ("ff", 0.9999, 1.0, None),
        ("sf", 1e-200, 0.0, None),
        ("quantile", 20.8, 20.6, None),
        ("Hf", np.inf, np.inf, None),
    ],
)
def test_a_value_well_inside_a_range(kind, near, far, value):
    assert _well_inside(kind, near, far) == value


def test_nothing_is_asked_where_the_level_allows_no_limit():
    # A sample whose power law is far outside every level
    rng = np.random.default_rng(1)
    model = sp.ExpoWeibull.fit(np.round(10 * rng.weibull(1.5, 60), 3))

    def never(*args):
        raise AssertionError("asked for a second range")

    for alpha_ci in (0.2, 0.05, 0.01):
        crit = chi2.ppf(1 - alpha_ci, 1)
        assert model.dist._lr_second_range(model, never, crit) is None
