"""The slopes that the likelihood-ratio bounds of a repair model's parameters
take from its likelihood."""

import numpy as np
import pytest

from surpyval._likelihood_ratio.profile import profile_bounds
from surpyval.tests.conformance.registry import CASE_BY_NAME, fitted

NAMES = [
    "GeneralizedRenewal",
    "GeneralizedRenewal[kijima ii]",
    "GeneralizedOneRenewal",
    "ARA",
    "ARI",
]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("repair", [0.1, 0.6])
def test_the_slopes_are_the_likelihood_s(name, repair):
    model = fitted(CASE_BY_NAME[name])
    at = np.array(model._mle_values(), dtype=float)
    at[0], at[1:] = repair, 1.1 * at[1:]
    h = 1e-5 * np.maximum(np.abs(at), 0.1)
    want = [
        (model._neg_ll(at + step) - model._neg_ll(at - step)) / (2 * size)
        for step, size in zip(np.diag(h), h)
    ]
    found = model._lr_region(slopes=True).neg_ll_grad(at)
    np.testing.assert_allclose(found, want, rtol=1e-6, atol=1e-6)


def test_a_slope_under_the_likelihood_s_round_off_is_none():
    # (from a q of 3e-16, the estimate, the searches followed a slope of 1e-14
    # on its log to a q of 0, ten times as slow as with differences)
    model = fitted(CASE_BY_NAME["GeneralizedRenewal"])
    slopes = model._lr_region(slopes=True).neg_ll_grad
    at = np.array(model._mle_values(), dtype=float)
    at[1:] *= 1.1
    at[0] = 1e-16
    assert slopes(at)[0] == 0.0 and np.all(slopes(at)[1:] != 0.0)
    at[0] = 1e-9
    assert slopes(at)[0] > 1.0


@pytest.mark.parametrize("name", ["GeneralizedRenewal", "ARI"])
def test_a_parameter_s_ends_are_those_by_differences(name):
    model = fitted(CASE_BY_NAME[name])
    for parameter in model.parameter_names:
        found = [
            profile_bounds(
                model._lr_region(slopes), parameter, 0.05, "two-sided"
            )
            for slopes in (True, False)
        ]
        np.testing.assert_allclose(*found, rtol=1e-10)


def test_with_covariates_the_searches_take_differences():
    model = fitted(CASE_BY_NAME["ProportionalIntensityRenewal"])
    assert model._lr_region(slopes=True).neg_ll_grad is None
