"""ExpoWeibull bounds whose end is far from a fit next to the power law.

Next to the power law the likelihood is nearly level in ``beta``, and a
level can allow members with a ``beta`` of a few units or less too, far
away along a narrow region. A search from the fit stayed by the law and
gave its own end: 0.4769 for 0.4080, on a verified fit and in silence, and
16.4 for 26.5 where the fit had run off to the law.

Each end here is a member written down, whose likelihood is worked out by a
formula of the test's own, and one just past it that no member reaches.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import chi2

import surpyval as sp
from surpyval.utils.no_maximum import fit_anyway


@pytest.fixture(autouse=True)
def made_anyway():
    """Many of these data are proven to have no maximum and a plain fit
    refuses them (``test_expo_weibull_maximum.py``): what is looked at here is
    the fit that a bootstrap, say, makes all the same."""
    with fit_anyway():
        yield


#: 16 failures among 20 units: verified, with a ``beta`` of 157
NEXT_TO_IT = dict(
    x=[2.44, 2.45, 3.16, 3.37, 3.43, 3.82, 4.4, 4.42, 4.45, 5.54, 5.82, 6.38]
    + [7.16, 7.99, 8.1, 8.29, 9.34, 9.39, 9.56, 9.69],
    c=[0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
)
#: 8 failures, a local maximum below the law; and 8 whose fit runs off to it
BELOW = dict(x=[20.86, 17.32, 11.2, 3.46, 4.8, 18.86, 10.16, 28.33])
RAN_OFF = dict(x=[14.58, 9.25, 6.87, 9.03, 8.61, 12.1, 13.78, 4.29])
#: 13 failures whose fit runs off too, and where a search's first step from
#: far along the region went over a cliff beside the last failure
CLIFF = dict(
    x=[8.647, 9.142, 7.965, 7.824, 9.337, 4.147, 10.21, 3.933, 8.193]
    + [6.038, 3.104, 1.886, 7.135]
)
#: The data, what is asked at 95%, the side, what was given, and the end
CASES = {
    "verified": (NEXT_TO_IT, "sf", 5.68, 0, 0.4768825, 0.4080338),
    "local maximum": (BELOW, "quantile", 0.8, 1, 28.75911, 29.87579),
    "ran off": (RAN_OFF, "quantile", 0.99, 1, 16.42192, 26.47833),
    "over a cliff": (CLIFF, "sf", 9.18, 0, 0.10702, 0.06833774),
}


def _fit(data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.ExpoWeibull.fit(**data)


def _log_f(x, theta):
    """``log F`` and the log density, at the logs of the parameters."""
    log_z = np.exp(theta[1]) * (np.log(x) - theta[0])
    z = np.exp(log_z)
    log_g = np.where(z > 0.7, np.log1p(-np.exp(-z)), np.log(-np.expm1(-z)))
    log_g = np.where(log_z < -20, log_z, log_g)
    log_f = np.exp(theta[2]) * log_g
    return log_f, theta[1] + theta[2] - np.log(x) + log_z - log_g + log_f - z


def _neg_ll(theta, data):
    x = np.array(data["x"])
    c = np.array(data.get("c", np.zeros(x.size)))
    log_f, density = _log_f(x, theta)
    return -np.where(c == 0, density, np.log(-np.expm1(log_f))).sum()


def _law_neg_ll(data):
    """The least of the power law ``(x / b)**c`` with its end on the
    largest time, a failure."""
    x = np.array(data["x"])
    c = x.size / np.log(x.max() / x).sum()
    return -(np.log(c / x) + c * np.log(x / x.max())).sum()


def _psi(on, at, theta):
    if on == "sf":
        log_f, _ = _log_f(at, theta)
        return np.log(-np.expm1(log_f)) - log_f
    root = np.log(at) / np.exp(theta[2])
    return theta[0] + np.log(-np.log(-np.expm1(root))) / np.exp(theta[1])


def _reference(data, on, at, side, least):
    """The function's end over the region, by a search from a ``beta`` of
    1 to 6, a step at a time."""
    sign = 1 if side else -1
    most = least + chi2.ppf(0.95, 1) / 2
    best = -np.inf
    with np.errstate(all="ignore"):
        for beta, mu in ((3.0, 1.0), (2.0, 1.0), (1.0, 3.0), (6.0, 0.3)):
            v = np.log([np.median(data["x"]), beta, mu])
            for reach in (1.0, 1.0, 1.0, 0.3, 0.3, 0.3, 0.1, 0.1):
                found = minimize(
                    lambda v: -sign * _psi(on, at, v),
                    v,
                    method="SLSQP",
                    bounds=[(k - reach, k + reach) for k in v],
                    constraints=[
                        {
                            "type": "ineq",
                            "fun": lambda v: most - _neg_ll(v, data),
                        }
                    ],
                    options={"ftol": 1e-12, "maxiter": 200},
                ).x
                if _neg_ll(found, data) <= most + 1e-8:
                    v = found
            if _neg_ll(v, data) <= most + 1e-8:
                best = max(best, sign * _psi(on, at, v))
    value = sign * best
    return 1 / (1 + np.exp(-value)) if on == "sf" else np.exp(value)


@pytest.mark.parametrize("name", list(CASES))
def test_a_bound_reaches_the_far_side_of_the_region(name):
    data, on, at, side, was, reaches = CASES[name]
    model = _fit(data)
    said = {"verified": "not proven", "local maximum": name}
    assert model.maximum == said.get(name, "no finite maximum")
    least = model.neg_ll() if "c" in data else _law_neg_ll(data)
    assert _reference(data, on, at, side, least) == pytest.approx(
        reaches, rel=1e-5
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if on == "sf":
            got = np.ravel(model.cb(at, on="sf", method="lr"))
        else:
            got = np.ravel(model.quantile_cb(at, method="lr"))
    assert bool(caught) is (name != "verified")
    assert got[side] == pytest.approx(reaches, rel=1e-5)
    assert abs(got[side] / was - 1) > 0.03
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check = model.bound_check(at, on=on)
    assert check.status == ["agrees", "agrees"], check
