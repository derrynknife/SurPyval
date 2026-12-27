"""Frailty data whose likelihood is proven to have no highest point: an
ordinary peak is kept, with a warning, and data without one are refused."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.regression.frailty import _ordinary_peak as op
from surpyval.univariate.regression.frailty import frailty_fitter as ff
from surpyval.univariate.regression.frailty.frailty_fitter import (
    FrailtyFitter,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError

#: Failures at the last age of every group, two together in some: no maximum.
#: The groups are alike enough for a peak without a frailty
ALIKE = {
    "x": [9, 9, 10, 1.8, 11, 4.1, 1.1, 7, 2.6, 4.5, 10, 2.8, 5.1, 7, 6.7]
    + [3.1, 11, 6, 9, 6, 9],
    "c": [0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1],
    "groups": [0, 0, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 7, 8, 9]
    + [10],
}
#: and here for one with a frailty
PEAK = {
    "x": [8, 8, 1.4, 10, 10, 3.7, 6.8, 5, 5, 3.5, 8, 6.5, 2.1, 9, 9, 8.4, 9]
    + [8.4, 8],
    "c": [0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1],
    "groups": [0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 6],
}
#: Groups that differ, and nothing within them: no peak
NO_PEAK = {
    "x": [5, 5, 8, 8, 9],
    "c": [0, 0, 0, 0, 1],
    "groups": [0, 0, 1, 1, 2],
}


def told(fit):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = fit()
    return model, [str(w.message) for w in caught]


@pytest.mark.parametrize(
    "family, rows, theta",
    [
        ("gamma", PEAK, 0.5963),
        ("gamma", ALIKE, 0.0),
        ("lognormal", ALIKE, 0.0),
        ("positive_stable", ALIKE, 0.0),
    ],
)
def test_an_ordinary_peak_is_kept(family, rows, theta):
    fitter = FrailtyFitter.create(sp.Weibull, family)
    model, said = told(lambda: fitter.fit(**rows))
    np.testing.assert_allclose(model.theta, theta, atol=1e-3)
    assert model.maximum == "local maximum"
    assert model.maximum_exists is False and model.maximum_gap is None
    local = [m for m in said if m.startswith("A local maximum: ")]
    assert len(local) == 1 and "no highest point" in local[0]
    assert "ExponentialFrailty" in local[0]
    # a peak: lower all about it
    data = model._fit_data
    nat = np.r_[model.dist_params, model.theta]
    neg_ll = fitter._neg_ll_of(nat, data, 0)
    for j in range(3):
        for step in (-0.02, 0.02):
            at = nat.copy()
            at[j] += step * max(at[j], 0.1)
            if at[-1] >= 0:
                assert fitter._neg_ll_of(at, data, 0) > neg_ll
    # its bounds can be had, and it is saved as it is
    assert np.all(np.isfinite(model.param_cb("alpha")))
    again = sp.from_dict(model.to_dict())
    assert again.maximum == "local maximum" and again.maximum_exists is False


def test_the_likelihood_is_higher_far_out():
    """What the warning says: along the shape and the variance together the
    log-likelihood passes the peak's."""
    model, _ = told(lambda: sp.WeibullFrailty.fit(**PEAK))
    fitter = sp.WeibullFrailty
    values = [
        -fitter._neg_ll_of(np.array([4.0, t, t]), model._fit_data, 0)
        for t in (20.0, 50.0, 100.0, 200.0, 400.0)
    ]
    assert np.all(np.diff(values) > 0) and values[-1] > -model._neg_ll


@pytest.mark.parametrize("family", ["gamma", "lognormal", "positive_stable"])
def test_data_without_a_peak_are_refused(family):
    with pytest.raises(NoFiniteMaximumError, match="no peak at a usual"):
        FrailtyFitter.create(sp.Weibull, family).fit(**NO_PEAK)


def test_competing_risks():
    e = [None if c else "ab"[k % 2] for k, c in enumerate(PEAK["c"])]
    model, said = told(
        lambda: sp.CompetingRisksFrailty.fit(
            PEAK["x"], None, e, groups=PEAK["groups"]
        )
    )
    assert model.maximum == "local maximum" and model.maximum_exists is False
    assert sum(m.startswith("A local maximum: ") for m in said) == 1
    e = ["a", "b", "a", "b", None]
    with pytest.raises(NoFiniteMaximumError, match="no peak at a usual"):
        sp.CompetingRisksFrailty.fit(
            NO_PEAK["x"], None, e, groups=NO_PEAK["groups"]
        )


def test_the_peaks_of_a_known_curve():
    """Two peaks over the last argument, and a rise past them."""
    anp = op.anp

    def fun(v):
        s = v[-1]
        curve = anp.exp(-((s + 2.0) ** 2)) + 1.5 * anp.exp(-((s - 1.0) ** 2))
        return (v[0] - s) ** 2 - curve - 0.3 * anp.maximum(s - 3.0, 0.0)

    at = np.linspace(-6, 8, 57)
    found = op._peaks(fun, np.zeros(1), at, np.ones(1))
    np.testing.assert_allclose([p[-1] for p in found], [1.0, -2.0], atol=0.26)
    np.testing.assert_allclose([p[0] for p in found], [1.0, -2.0], atol=0.3)


@pytest.mark.parametrize(
    "x", [[1, 1, 3, 3], [[1, 2], [1, 2], [3, 4], [3, 4]]], ids=["ages", "seen"]
)
def test_a_covariate_that_explains_every_age(x):
    """The shape and the coefficient grow together, whatever the variance."""
    Z = [[1], [1], [0], [0]]
    with pytest.raises(NoFiniteMaximumError, match="law tightens") as caught:
        sp.WeibullFrailty.fit(x, Z=Z, groups=[0, 1, 0, 1])
    assert "Exponential" in str(caught.value)
    assert "fixed=" not in str(caught.value)


def test_one_group_is_told_of_no_test():
    _, said = told(
        lambda: sp.WeibullFrailty.fit([4, 7, 9, 12], groups=[0, 0, 0, 0])
    )
    said = " ".join(said)
    assert "one group says nothing" in said and "Test theta" not in said
    _, said = told(
        lambda: sp.WeibullFrailty.fit([4, 7, 9, 12], groups=[0, 1, 0, 1])
    )
    assert "Test theta = 0" in " ".join(said)


def _local(which):
    if which == "frailty":
        return told(lambda: sp.WeibullFrailty.fit(**PEAK))[0], "beta"
    if which == "no frailty":
        return told(lambda: sp.WeibullFrailty.fit(**ALIKE))[0], "beta"
    x = [47.2, 47.2, 18, 18, 18, 18, 18, 20.5, 20.5, 31.5, 31.5, 9, 9, 9]
    e = ["a", "b", "a", *[None] * 4, "b", None, "b", None, "b", None, None]
    groups = [0, 0, 1, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 4]
    fit = sp.CompetingRisksFrailty.fit
    return told(lambda: fit(x, None, e, groups=groups))[0], "a: beta"


@pytest.mark.parametrize("which", ["frailty", "no frailty", "causes"])
def test_what_a_local_maximum_says_and_refuses(which):
    """It is printed, and there is no likelihood ratio to take: the
    likelihood has no highest point to take it from."""
    model, name = _local(which)
    assert model.maximum == "local maximum"
    assert "Maximum: local. The likelihood has no highest" in repr(model)
    again = sp.from_dict(model.to_dict())
    assert "Maximum: local." in repr(again)
    with pytest.raises(ValueError, match="no likelihood-ratio bound here"):
        model.param_cb(name, method="lr")
    with pytest.raises(ValueError, match="no likelihood-ratio bound here"):
        model.cb([5.0], on="Hf", method="lr")
    assert np.all(np.isfinite(model.param_cb(name)))


def test_a_variance_of_0_there_is_not_sent_to_the_likelihood_ratio():
    for which in ("no frailty", "causes"):
        model, _ = _local(which)
        if model.theta > 0:
            continue
        bound, said = told(lambda model=model: model.param_cb("theta"))
        assert np.all(np.isnan(bound)) and len(said) == 1
        assert "no other interval" in said[0] and "lr" not in said[0]
    _, said = told(lambda: sp.WeibullFrailty.fit(**ALIKE))
    assert not any("likelihood ratio" in m or "'lr'" in m for m in said)


def test_other_fits_print_and_answer_as_before():
    x, groups = [4, 7, 9, 12, 5, 6, 15, 2], [0, 0, 1, 1, 2, 2, 3, 3]
    model, _ = told(lambda: sp.WeibullFrailty.fit(x, groups=groups))
    assert "Maximum: local" not in repr(model)
    assert np.all(np.isfinite(model.param_cb("beta", method="lr")))


#: Groups of ten, one after the other: a variance past 100 is best
APART = {"x": np.arange(1.0, 41.0), "groups": np.repeat(np.arange(4), 10)}

#: And ages near 1, near 100 and near 9,000
WORLDS_APART = {
    "x": np.concatenate(
        [np.linspace(low, 1.1 * low, 8) for low in (1.0, 100.0, 9e3)]
    ),
    "groups": np.repeat(np.arange(3), 8),
}


@pytest.mark.parametrize(
    "fit",
    [
        lambda: sp.CoxFrailty.fit(**APART, family="lognormal"),
        lambda: sp.CoxFrailty.fit(
            **APART, family="inverse_gaussian", tie_method="breslow"
        ),
        lambda: sp.CoxMixedEffects.fit(**APART),
        lambda: sp.WeibullFrailty.fit(**WORLDS_APART),
        lambda: FrailtyFitter.create(sp.Exponential, "inverse_gaussian").fit(
            **WORLDS_APART
        ),
    ],
    ids=["Cox", "Cox, IG", "mixed effects", "Weibull", "Exponential, IG"],
)
def test_a_very_large_variance_is_told_of(fit):
    model, said = told(fit)
    assert model.maximum in ("not proven", "verified")
    large = [m for m in said if "variance is very large (" in m]
    assert len(large) == 1


def test_a_usual_variance_or_one_that_was_given_is_not():
    fits = (
        lambda: sp.CoxFrailty.fit(**APART, family="lognormal", theta=300),
        lambda: sp.CoxMixedEffects.fit(**APART, variance=[300.0]),
        lambda: sp.WeibullFrailty.fit(**PEAK),
        lambda: sp.CoxFrailty.fit(PEAK["x"], groups=PEAK["groups"]),
    )
    for fit in fits:
        assert not any("very large" in m for m in told(fit)[1])


def test_a_second_search_does_not_take_the_long_way(monkeypatch):
    """Half of the failures at one age, where an ExpoWeibull without a
    frailty runs off: the second search went after it without a gradient for
    ten times as long as the fit took, and its end was turned down."""
    rng = np.random.default_rng([9710, 1, 5])
    x = 10 * rng.weibull(1.8, 24) + 0.6
    Z = rng.normal(size=(24, 1))
    x[:12] = x[0]
    looked = []
    without = ff._Search.without

    def look(self, res):
        looked.append(1)
        return without(self, res)

    monkeypatch.setattr(ff._Search, "without", look)
    monkeypatch.setattr(ff, "minimize", None)
    fitter = FrailtyFitter.create(sp.ExpoWeibull, "gamma")
    model, said = told(lambda: fitter.fit(x, Z=Z, groups=np.arange(24) % 6))
    np.testing.assert_allclose(model._neg_ll, 68.281534, atol=1e-5)
    assert model.maximum == "not proven" and looked
    # nor is it told of
    assert not any("did not reach" in m for m in said)


def test_a_second_search_that_does_not_settle_has_no_answer(monkeypatch):
    model, _ = told(lambda: sp.WeibullFrailty.fit(**PEAK))
    data = model._fit_data
    fitter = FrailtyFitter.create(sp.Weibull, "gamma")
    maps = ff._make_transforms(sp.Weibull, 2)
    search = ff._Search(fitter, data, data["Z"], [], *maps)
    at = np.r_[model.dist_params, model.theta]
    assert search.again_from(at) is not None

    def short(fun, u, **kw):
        return ff.SimpleNamespace(x=u, fun=float(fun(u)), stopped_short=True)

    monkeypatch.setattr(ff, "optimise_ph", short)
    monkeypatch.setattr(ff, "minimize", None)
    assert search.again_from(at) is None
    assert (
        search.without(ff.SimpleNamespace(x=maps[0](at, 0), fun=1e9)) is None
    )


def test_a_fit_keeps_its_answer_where_the_second_search_has_none(monkeypatch):
    """Through the whole of the fit, with a second search that is made."""
    rng = np.random.default_rng([9710, 1, 5])
    x = 10 * rng.weibull(1.8, 24) + 0.6
    Z = rng.normal(size=(24, 1))
    x[:12] = x[0]
    rows = {"x": x, "Z": Z, "groups": np.arange(24) % 6}
    fitter = FrailtyFitter.create(sp.ExpoWeibull, "gamma")
    first, _ = told(lambda: fitter.fit(**rows))
    asked = []

    def higher(self, res):
        nat = self.to_nat(res.x, self.n_beta)
        return np.r_[nat[:-1], 1e-3]

    def gives_up(self, nat):
        asked.append(nat)

    monkeypatch.setattr(ff._Search, "without", higher)
    monkeypatch.setattr(ff._Search, "again_from", gives_up)
    again, said = told(lambda: fitter.fit(**rows))
    assert asked and again.maximum == first.maximum == "not proven"
    assert again._neg_ll == first._neg_ll
    np.testing.assert_array_equal(again.dist_params, first.dist_params)
    assert not any("did not reach" in m for m in said)
