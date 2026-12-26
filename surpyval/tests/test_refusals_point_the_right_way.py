"""A refusal does not send its reader to another refusal, or to an argument
that is not there (principle 2). Each of these did."""

from inspect import signature

import numpy as np
import pytest

import surpyval as sp
import surpyval.recurrent as rc
from surpyval.univariate.parametric.parametric_fitter import ParametricFitter

RNG = np.random.default_rng(1)
X = 10 * RNG.weibull(1.5, 60)
Z = RNG.normal(size=(60, 2))
C = (RNG.random(60) < 0.3).astype(int)


def _says(call, *args, **kwargs):
    with pytest.raises(ValueError) as said:
        call(*args, **kwargs)
    return str(said.value)


@pytest.mark.parametrize(
    "fitter",
    [
        sp.Weibull,
        sp.WeibullPH,
        sp.LogNormalAFT,
        sp.WeibullPO,
        sp.WeibullAH,
        sp.WeibullDistributional,
        sp.RoystonParmarPO,
    ],
)
def test_a_weighted_fit_is_not_diagnosed(fitter):
    # A proportional odds or additive hazards fit was compared with refits
    # without its weights, and every p value was 0; the others spoke of
    # aic(), which nobody had asked for
    given = {} if fitter is sp.Weibull else {"Z": np.abs(Z)}
    model = fitter.fit(X, c=C, w=np.full(60, 3.0), **given)
    said = _says(model.diagnose)
    assert said.startswith("diagnose() is not available for a fit with weigh")
    # What it says to use
    name = model.parameter_names[-1]
    assert np.all(np.isfinite(model.param_cb(name)))
    assert "param_cb(name)" in said
    assert ("covariates' form" in said) == bool(given)


@pytest.mark.parametrize(
    "fitter", [rc.CrowAMSAA, rc.HPP, rc.ARA, rc.AndersenGill, rc.GhoshLin]
)
def test_repeated_events_are_not_sent_to_counts(fitter):
    # n of exact events is refused too
    said = _says(fitter.fit, [1.0, 2.0], w=[1.0, 1.0])
    assert "no model of repeated events does" in said
    assert "counts" not in said


def _without_a_plot():
    """The distributions that probability plotting does not fit."""
    held = {}
    for name in dir(sp):
        dist = getattr(sp, name)
        if isinstance(dist, ParametricFitter) and not dist.supports_mpp:
            held[dist.name] = dist
    return held


@pytest.mark.parametrize(
    "name", ["Gamma", "GeneralizedGamma", "Gompertz", "InverseGaussian"]
)
def test_what_fits_a_distribution_without_a_probability_plot(name):
    dist = _without_a_plot()[name]
    said = _says(dist.fit, X, how="MPP")
    for how in ("MLE", "MPS", "MSE", "MOM"):
        assert repr(how) in said
        assert np.all(np.isfinite(dist.fit(X, how=how).params))


def test_a_law_of_counts_is_not_sent_to_spacings():
    for name, dist in _without_a_plot().items():
        if dist.discrete and "how" in signature(dist.fit).parameters:
            said = _says(dist.fit, np.ceil(X), how="MPP")
            assert "'MPS'" not in said, name


def test_the_note_of_a_recurrent_cox_model_is_of_its_own_summary():
    # summary(robust=True, cluster=...), which it does not take
    i = np.repeat(np.arange(15), 4)
    x = np.sort(RNG.uniform(1, 50, (15, 4)), axis=1).ravel()
    c = np.tile([0, 0, 0, 1], 15)
    z = np.repeat(RNG.normal(size=15), 4)[:, None]
    model = rc.AndersenGill.fit(x, z, i, c)
    notes = " ".join(model.diagnose().notes)
    assert "cluster=" not in notes and "summary() gives them" in notes
    assert "se(coef)" in model.summary()


def test_weights_in_data_name_every_fit_that_takes_them():
    held = sp.SurpyvalData(X, c=C, Z=Z, w=np.full(60, 1.5))
    said = _says(sp.WeibullFrailty.fit, held, groups=np.arange(60) % 6)
    for name in ("CompetingRisksProportionalHazards", "FineGray"):
        assert name in said
