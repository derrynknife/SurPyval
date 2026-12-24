"""A growth model's likelihood-ratio bound below the ordinary levels warns
where the model's limiting process is inside the likelihood-ratio region
(``recurrent.parametric._bounds.warn_limit_inside``).

The searches run over the model's parameters, which only approach the
limit (a constant rate as ``b`` falls with ``a b`` held, for a
Goel-Okumoto), so a bound whose extreme is at the limit is short of it
and the check after the search cannot see it: the faults left are
infinite at the limit, and a fit's ``a`` grows without bound towards it.
The bounds are as they were; they warn.
"""

import warnings

import numpy as np
import pytest
from scipy.stats import chi2

from surpyval.recurrent.parametric._bounds import limit_deviance
from surpyval.tests._helpers import fresh_conformance_fit

_LIMIT = "is inside the likelihood-ratio region at this level"


def _call(f):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = np.asarray(f(), dtype=float)
    return out, [str(w.message) for w in caught]


def test_goel_okumoto_limit_deviance_is_the_constant_rates():
    # The fixture: 25 failures of three systems each observed to 60; the
    # constant rate's greatest log-likelihood is n log(n / T) - n.
    model = fresh_conformance_fit("GoelOkumoto")
    fitted = -float(model._neg_ll(np.asarray(model.params, dtype=float)))
    n, T = 25, 180.0
    assert limit_deviance(model) == pytest.approx(
        2 * (fitted - (n * np.log(n / T) - n)), rel=1e-12
    )
    assert limit_deviance(model) == pytest.approx(16.98507, abs=1e-5)


@pytest.mark.parametrize(
    "name, call, value",
    [
        # (at the limit the faults left are infinite and a grows without
        # bound, which its bound says: it was 18.99794752, where a search
        # stopped. The change point's is not
        # held: its search ends short of the limit where it happens to,
        # at 0.2095 or, on a processor without AVX-512, at 0.1738)
        (
            "InflectionS",
            lambda m, a: m.param_cb(
                "a", alpha_ci=a, method="lr", bound="upper"
            ),
            np.inf,
        ),
        (
            "ChangePoint",
            lambda m, a: m.iif_cb(
                [55.0], alpha_ci=a, method="lr", bound="upper"
            ),
            None,
        ),
        (
            "GoelOkumoto",
            lambda m, a: m.remaining_faults_cb(
                50.0, alpha_ci=a, method="lr", bound="upper"
            ),
            9.68307132e306,
        ),
    ],
)
def test_a_bound_with_the_limit_inside_the_region_warns(name, call, value):
    model = fresh_conformance_fit(name)
    deviance = limit_deviance(model)
    crit = chi2.ppf(1 - 2e-6, 1)
    assert deviance < crit
    out, messages = _call(lambda: call(model, 1e-6))
    if value is None:
        nearer, _ = _call(lambda: call(model, 1e-3))
        assert np.ravel(nearer)[0] < np.ravel(out)[0] < np.inf
    else:
        assert float(np.ravel(out)[0]) == pytest.approx(value, rel=1e-6)
    found = [m for m in messages if _LIMIT in m]
    assert len(found) == 1, messages
    assert "alpha_ci=1e-06 (upper)" in found[0]
    assert f"{deviance:.4g}" in found[0]
    assert "method='parametric_bootstrap'" in found[0]


@pytest.mark.parametrize("alpha_ci", [0.2, 0.05, 0.01])
def test_no_limit_warning_at_the_ordinary_levels(alpha_ci):
    model = fresh_conformance_fit("GoelOkumoto")
    _, messages = _call(
        lambda: model.remaining_faults_cb(
            50.0, alpha_ci=alpha_ci, method="lr", bound="upper"
        )
    )
    assert not [m for m in messages if _LIMIT in m], messages


def test_no_limit_warning_where_the_limit_is_outside_the_region():
    # YamadaDelayedS: its limit's deviance, 65.7, is above the critical
    # value at 1e-6 (23.9)
    model = fresh_conformance_fit("YamadaDelayedS")
    assert limit_deviance(model) > chi2.ppf(1 - 2e-6, 1)
    _, messages = _call(
        lambda: model.iif_cb([50.0], alpha_ci=1e-6, method="lr", bound="upper")
    )
    assert not [m for m in messages if _LIMIT in m], messages


@pytest.fixture(scope="module")
def inverse_gaussian_frailty():
    from surpyval import CrowAMSAA
    from surpyval.tests.conformance.registry_fixtures import (
        frailty_recurrent_data,
    )

    d = frailty_recurrent_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CrowAMSAA.fit(
            d["x"], d["i"], d["c"], d["n"], frailty="inverse_gaussian"
        )


@pytest.mark.parametrize("alpha_ci", [1e-3, 1e-6])
def test_inverse_gaussian_frailty_bound_with_its_limit_inside_warns(
    inverse_gaussian_frailty, alpha_ci
):
    # #1863: the upper bound on the cumulative incidence at 55 is where
    # the search stopped, 1.6e154 at 1e-3; the limit of the likelihood as
    # theta grows has a deviance of 10.0954 (the review of #1888, from
    # the Laplace transforms in closed form), inside the two-sided region
    # from about 0.0015.
    out, messages = _call(
        lambda: inverse_gaussian_frailty.cif_cb(
            55.0, alpha_ci=alpha_ci, method="lr"
        )
    )
    found = [m for m in messages if _LIMIT in m]
    assert len(found) == 1, messages
    assert "10.1" in found[0]
    assert "method='bootstrap'" in found[0]


def test_inverse_gaussian_frailty_bound_at_95_percent_does_not_warn(
    inverse_gaussian_frailty,
):
    _, messages = _call(
        lambda: inverse_gaussian_frailty.cif_cb(
            55.0, alpha_ci=0.05, method="lr"
        )
    )
    assert not [m for m in messages if _LIMIT in m], messages


def test_the_limit_rule_is_below_the_ordinary_levels_only():
    # One system observed to 60 with nine failures: the limit's deviance,
    # 4.463, is inside the two-sided region at alpha_ci 0.01 (critical
    # value 6.635). The rule is for levels below 0.01 only: silent at
    # 0.01, a warning at 0.0099.
    from surpyval.recurrent import GoelOkumoto

    x = [2.1, 5.9, 9.3, 12.7, 16.1, 19.9, 24.3, 30.4, 42.3, 60.0]
    model = GoelOkumoto.fit(x, c=[0] * 9 + [1])
    deviance = limit_deviance(model)
    assert deviance == pytest.approx(4.463, abs=1e-3)
    assert deviance < chi2.ppf(0.99, 1)
    _, messages = _call(
        lambda: model.iif_cb([30.0], alpha_ci=0.01, method="lr")
    )
    assert not [m for m in messages if _LIMIT in m], messages
    _, messages = _call(
        lambda: model.iif_cb([30.0], alpha_ci=0.0099, method="lr")
    )
    found = [m for m in messages if _LIMIT in m]
    assert len(found) == 1, messages
    # (one system: the case bootstrap is refused, and not named)
    assert "Use method='parametric_bootstrap'." in found[0]
