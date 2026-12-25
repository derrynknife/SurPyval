"""Likelihood-ratio answers of an additive hazards fit on the boundary of its
support say that the chi-squared distribution they are read against does not
hold there: ``likelihood_ratio_test()``'s p-value can be too small, and a bound
on the coefficient, or on a function of it, too narrow.
"""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests._helpers import quietly
from surpyval.univariate.regression.additive_hazards._boundary import (
    held_point,
)

RayleighAH = sp.AH(sp.Rayleigh)
Z1 = [[1.0]]


def _groups(protects):
    """Two groups of 12, the second failing later or sooner. Protected, its
    first failure, at 5.1, stops the coefficient: ``H = 0`` there."""
    first = [2.1, 3.4, 4.9, 5.6, 6.8, 7.7, 8.3, 9.0, 10.2, 11.4, 12.9, 15.1]
    later = [5.1, 7.9, 9.6, 11.2, 12.4, 13.3, 14.8, 16.0, 17.5, 19.2, 21.3, 24]
    sooner = [0.4, 0.9, 1.3, 1.8, 2.5, 3.1, 3.8, 4.4, 5.3, 6.2, 7.5, 9.1]
    x = np.array(first + (later if protects else sooner), dtype=float)
    return x, np.repeat([0.0, 1.0], 12)[:, None]


def _fit(fitter=sp.WeibullAH, protects=True, **kwargs):
    return quietly(fitter.fit, *_groups(protects), **kwargs)


def _said(call):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        call()
    return [str(w.message) for w in record if "chi-squared" in str(w.message)]


BOUNDS = {
    "a coefficient": lambda m: m.param_cb("coef_0", method="lr"),
    "a coefficient, one side": lambda m: m.param_cb(
        "coef_0", bound="lower", method="lr"
    ),
    "sf": lambda m: m.cb([6.0, 9.0], Z1, method="lr"),
    "hf": lambda m: m.cb([6.0], Z1, on="hf", method="lr"),
    "sf from an age on": lambda m: m.cs_cb([3.0], 6.0, Z1, method="lr"),
    "a restricted mean": lambda m: m.rmst_cb(9.0, [[0.0]], method="lr"),
    "a path": lambda m: m.cb_tvc(9.0, [[0.0], [1.0]], [0.0, 4.0], method="lr"),
    "a quantile": lambda m: m.quantile_cb([0.1, 0.5], Z1, method="lr"),
}


@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize("fitter", [sp.WeibullAH, RayleighAH])
def test_the_observation_that_holds_the_fit(fitter, center):
    # Against the cumulative hazard written out: b x takes away all of
    # (x / a) ** k at the group's first failure
    model = _fit(fitter, center=center)
    assert held_point(model) == 5.1
    *base, b = (float(p) for p in model.params)
    a, k = base if len(base) == 2 else (base[0] * np.sqrt(2.0), 2.0)
    middle = 0.5 if center else 0.0
    H = (5.1 / a) ** k + b * (1.0 - middle) * 5.1
    assert abs(H) < 1e-6 * (5.1 / a) ** k
    # (about the means the other group is the one with the lower hazard, and
    # its first failure, at 2.1, holds the fit)
    other = _fit(fitter, protects=False, center=center)
    assert held_point(other) == (2.1 if center else None)


@pytest.mark.parametrize("what", list(BOUNDS))
def test_a_bound_says_it_once_a_call(what):
    model = _fit()
    for _ in range(2):  # (the search is kept, and the warning is not)
        (said,) = _said(lambda: BOUNDS[what](model))
        assert said.startswith("These likelihood-ratio bounds can be too")
        assert "held by the observation at x = 5.1" in said
        assert "method='wald'" in said
    assert not _said(lambda: BOUNDS[what](_fit(protects=False)))


def test_the_test_says_it():
    model = _fit()
    (said,) = _said(model.likelihood_ratio_test)
    assert said.startswith("This p-value can be too small.")
    assert "p_values has the Wald test" in said
    assert not _said(_fit(protects=False).likelihood_ratio_test)


@pytest.mark.parametrize("fitter", [sp.WeibullAH, sp.ExponentialAH])
def test_no_wald_bound_is_named_where_there_is_none(fitter):
    # Nobody in the second group failed: its hazard is at 0 at the last time
    # it was seen, where nothing curves the likelihood, and there is no
    # covariance
    x, Z = _groups(True)
    model = quietly(fitter.fit, x, Z, c=Z[:, 0].astype(int))
    assert np.all(np.isnan(quietly(model.param_cb, "coef_0")))
    (said,) = _said(lambda: model.param_cb("coef_0", method="lr"))
    assert "There is no Wald bound to use in its place" in said
    assert "method='wald'" not in said
    (said,) = _said(model.likelihood_ratio_test)
    assert "There is no Wald test" in said and "p_values" not in said


@pytest.mark.parametrize(
    "fitter", [sp.WeibullAH, sp.ExponentialAH, RayleighAH]
)
def test_a_baseline_estimated_at_0_is_on_the_boundary(fitter):
    # Nobody in the first group failed: the same data, the groups the other
    # way round. No observation holds the fit, whose baseline is at 0
    x, Z = _groups(True)
    c = Z[:, 0].astype(int)
    model = quietly(fitter.fit, x, 1.0 - Z, c=c)
    assert held_point(model) is None
    (said,) = _said(lambda: model.param_cb("coef_0", method="lr"))
    assert "support (the baseline hazard is estimated at 0)" in said
    (said,) = _said(model.likelihood_ratio_test)
    assert "support (the baseline hazard is estimated at 0)" in said
    if fitter is sp.ExponentialAH:
        # One model whichever group is called 0, and one answer
        other = quietly(fitter.fit, x, Z, c=c)
        for group in (0.0, 1.0):
            np.testing.assert_allclose(
                quietly(model.cb, 6.0, [[1.0 - group]], method="lr"),
                quietly(other.cb, 6.0, [[group]], method="lr"),
                atol=1e-5,
            )


def test_what_is_not_affected_says_nothing():
    model = _fit()
    # (outside the support there is no bound to be too narrow)
    assert not _said(lambda: model.cb(1.0, Z1, method="lr"))
    assert not _said(lambda: model.param_cb("beta", method="lr"))
    assert not _said(lambda: model.param_cb("coef_0"))
    assert not _said(lambda: model.cb([6.0], Z1))
    # ... nor another family, whose support does not move
    other = _fit(sp.WeibullPH)
    assert held_point(other) is None
    assert not _said(other.likelihood_ratio_test)


def test_a_model_of_several_causes_names_the_cause():
    # The second group has no failure of cause 2, so that cause's hazard is
    # taken to 0 in it: at each of its ages, the last of which holds the fit
    x, Z = _groups(True)
    e = np.where(np.arange(24) % 2, 2, 1)
    e[12:] = 1
    model = quietly(
        sp.ParametricCompetingRisksRegression.fit,
        x,
        Z,
        e,
        model=sp.ExponentialAH,
    )
    assert held_point(model.models[1]) is None
    assert held_point(model.models[2]) is not None
    (said,) = _said(lambda: model.cb(6.0, Z1, event=1, method="lr"))
    assert "held by the observation of cause 2 at x = " in said
    assert "There is no Wald bound" in said


def test_the_law_that_does_not_hold():
    # 400 samples of two groups with no difference (a Rayleigh, 20 lives
    # each): far more than 5% have a p-value below 0.05. In 10,000 samples it
    # was 10%. With a true 5%, 32 or more of 400 has a chance of 0.7%
    rng = np.random.default_rng(20261225)
    Z = np.repeat([0.0, 1.0], 20)[:, None]
    small = held = 0
    for _ in range(400):
        x = 10.0 * rng.weibull(2.0, 40)
        model = quietly(RayleighAH.fit, x, Z)
        low = quietly(model.likelihood_ratio_test)["p_value"] < 0.05
        small += low
        held += low and held_point(model) is not None
    assert small >= 32
    # ... and most of them on the boundary, where it is said
    assert held > small / 2
