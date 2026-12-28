"""A fit that passes every check made at it, on a model and data for which
SurPyval has no proof of the maximum, says ``"not proven"`` (principle 13).

``"verified"`` is a claim about every parameter value there is, and is kept
for a fit with a proof (``maximum_gap``). The word is all that differs: a
fit that is ``"not proven"`` warns of nothing and is used as before.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

import surpyval as sp
from surpyval.univariate.parametric.fitters.gompertz_proof import gap
from surpyval.utils.no_maximum import (
    AT_A_MAXIMUM,
    MAXIMUM_STATES,
    PASSED_CHECKS,
    combined_maximum,
    reached,
)


def _fit(fit, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = fit(*args, **kwargs)
    return model, [str(w.message) for w in caught]


LIVES = np.random.default_rng([13, 1]).weibull(1.8, 60) * 10 + 1
CENSORED = np.where(np.arange(60) % 4 == 0, 1, 0)
UNIT = np.random.default_rng([13, 2]).beta(2.0, 3.0, 60)


@pytest.mark.parametrize(
    "dist, x, c, extra",
    [
        # Families with no proof on these data
        (sp.Gamma, LIVES, CENSORED, {"tl": 0.5}),
        (sp.Beta, UNIT, CENSORED, {"tl": 1e-3}),
        (sp.GeneralizedGamma, LIVES, CENSORED, {}),
        # ... with a limited share, or zeros, on data that have none
        (sp.Weibull, LIVES, CENSORED, {"lfp": True, "tl": 0.5}),
        (sp.Gompertz, LIVES, CENSORED, {"lfp": True}),
        # ... and with a window on data that have a proof without one
        (sp.Gamma, LIVES, None, {"tr": 40.0}),
        (sp.LogLogistic, LIVES, None, {"tl": 0.5, "lfp": True}),
    ],
)
def test_no_proof_is_not_proven_and_warns_of_nothing(dist, x, c, extra):
    model, said = _fit(dist.fit, x, c=c, **extra)
    assert model.maximum == "not proven"
    assert model.maximum_gap is None
    assert said == []
    # (and the printout does not mention it)
    assert "proven" not in repr(model)
    assert np.all(np.isfinite(model.standard_errors()))


@pytest.mark.parametrize(
    "fit",
    [
        lambda z: sp.WeibullPO.fit(LIVES, z, c=CENSORED),
        lambda z: sp.WeibullAH.fit(LIVES, np.exp(z), c=CENSORED),
    ],
    ids=["WeibullPO", "WeibullAH"],
)
def test_a_regression_with_no_proof_is_not_proven(fit):
    z = np.random.default_rng([13, 3]).normal(size=(60, 1))
    model, said = _fit(fit, z)
    assert model.maximum in ("not proven", "local maximum")
    assert model.maximum_gap is None
    assert said == []


@pytest.mark.parametrize(
    "dist, x, c, extra",
    [
        (sp.Weibull, LIVES, CENSORED, {}),
        (sp.Gamma, LIVES, None, {}),
        (sp.Gamma, LIVES, CENSORED, {}),
        (sp.Beta, UNIT, CENSORED, {}),
        (sp.GeneralizedGamma, LIVES, None, {}),
        (sp.Exponential, LIVES, CENSORED, {"tl": 0.5}),
        (sp.Weibull, LIVES, CENSORED, {"lfp": True}),
        (sp.LogNormal, np.r_[LIVES, 0, 0, 0], None, {"zi": True}),
        # An exact formula is the maximum itself
        (sp.Normal, LIVES, None, {}),
    ],
)
def test_verified_comes_with_its_proof(dist, x, c, extra):
    model, said = _fit(dist.fit, x, c=c, **extra)
    assert model.maximum == "verified" and said == []
    assert 0 <= model.maximum_gap <= 1e-6


def test_of_two_peaks_the_higher_is_verified():
    # A Gompertz whose units were found failed by 1, 2 and 4: one peak has a
    # falling hazard (shape -1.106, log-likelihood -121.6573) and one a
    # rising hazard (shape 1.0107, -119.0408), both with a zero gradient and
    # a log-likelihood that curves down
    model, _ = _fit(
        sp.Gompertz.fit,
        [1, 4, 2, 1, 3],
        c=[-1, -1, 0, 1, 1],
        n=[13, 30, 2, 7, 180],
    )
    assert model.maximum == "verified" and model.maximum_gap <= 1e-6
    assert model.neg_ll() == pytest.approx(119.0408, abs=1e-4)

    def at_shape(shape):
        def at(log_scale):
            values = (shape, np.exp(log_scale), 0.0, 0.0, 1.0)
            return float(sp.Gompertz._neg_ll_func(model.surv_data, *values))

        return at

    def profile(shape):
        return minimize_scalar(
            at_shape(shape), bounds=(-15, 5), method="bounded"
        ).fun

    lower_peak, beside = profile(-1.1060), (profile(-1.3), profile(-0.9))
    assert lower_peak == pytest.approx(121.6573, abs=1e-4)
    assert lower_peak < min(beside)
    # ... and the lower one is not taken for it, a fit from beside it included
    rate = float(np.exp(minimize_scalar(at_shape(-1.1060)).x))
    assert gap(model.surv_data, [-1.1060, rate]) is None


def test_two_peaks_with_a_share_of_zeros_and_the_higher_is_proven():
    # Failed at 4, by 1, after 0 and by 3: a peak with no zeros (shape
    # 0.8945) and a lower one with a third of them (shape 4.2986, a
    # log-likelihood 0.0771 lower)
    xl, xr = [4, -np.inf, 1e-9], [4, 1, 3]
    model, _ = _fit(sp.Weibull.fit, xl=xl, xr=xr, zi=True)
    assert model.maximum == "verified" and model.maximum_gap <= 1e-6
    assert model.neg_ll() == pytest.approx(3.861984, abs=1e-5)
    assert model.f0 == 0


def test_the_word_changes_no_choice_and_no_bound():
    # ``fit_best`` ranks a fit that is not proven among the proven ones,
    # and its bounds are offered with no word said
    best, said = _fit(
        sp.fit_best,
        LIVES,
        c=CENSORED,
        tl=0.5,
        include=["Weibull", "Gamma"],
    )
    assert best.dist.name in ("Weibull", "Gamma") and said == []
    gamma, _ = _fit(sp.Gamma.fit, LIVES, c=CENSORED, tl=0.5)
    assert gamma.maximum == "not proven"
    for method in ("wald", "lr"):
        bound, said = _fit(gamma.cb, 5.0, on="sf", method=method)
        assert np.all(np.isfinite(bound)) and said == []


def test_the_word_survives_a_save():
    model, _ = _fit(sp.Gamma.fit, LIVES, c=CENSORED, tl=0.5)
    saved = model.to_dict()
    assert saved["maximum"] == "not proven" and "maximum_gap" not in saved
    again = sp.Gamma.fit(LIVES, c=CENSORED).from_dict(saved)
    assert again.maximum == "not proven" and again.to_dict() == saved


def test_the_states_and_the_groups_of_them():
    assert set(PASSED_CHECKS) < set(AT_A_MAXIMUM) < set(MAXIMUM_STATES)
    # The default for a fit that passes its checks is that nobody proved it
    assert reached(True) == "not proven"
    assert reached(True, proven=True) == "verified"
    assert reached(False) == "unverified"
    # A model fitted in parts is proven only where every part is
    assert combined_maximum(["verified", "not proven"]) == "not proven"
    assert combined_maximum(["not proven", "unverified"]) == "unverified"
