"""A regression's ``fit_bayes(data)`` reads the ``SurpyvalData`` as its
``fit`` does (#1602, item 9). It asked for the covariates, which the data
held, and told a user who gave them to leave them out."""

import numpy as np
import pandas as pd
import pytest

import surpyval as sp
import surpyval.recurrent as rc

RNG = np.random.default_rng(3)
Z = np.column_stack([np.tile([0.0, 1.0], 20), RNG.normal(size=40).round(2)])
X = 10 * RNG.weibull(1.5, 40) * np.exp(-0.4 * Z[:, 0])
C = np.tile([0, 0, 0, 1], 10)
NAMES = ["hot", "load"]


@pytest.mark.parametrize(
    "fitter", [sp.WeibullPH, sp.WeibullAFT, sp.CoxPH, sp.RoystonParmarPH]
)
def test_the_covariates_and_their_names(fitter):
    data = sp.SurpyvalData(X, c=C, Z=Z, covariate_names=NAMES, unit="hours")
    got = fitter.fit_bayes(data)
    arrays = fitter.fit_bayes(X, pd.DataFrame(Z, columns=NAMES), c=C)
    np.testing.assert_allclose(got.params, arrays.params, rtol=1e-6)
    assert got.parameter_names == arrays.parameter_names
    assert got.parameter_names[-2:] == NAMES
    assert got.unit == "hours"


def test_repairs_with_covariates():
    i = np.repeat(np.arange(8), 4)
    x = np.tile([20.0, 55, 80, 110], 8) + np.arange(32) / 100
    c = np.tile([0, 0, 0, 1], 8)
    z = np.repeat(np.arange(8) % 2, 4).astype(float)[:, None]
    data = sp.SurpyvalData(x, c=c, i=i, Z=z)
    for fitter in (rc.ProportionalIntensityHPP, rc.ProportionalIntensityNHPP):
        got, arrays = fitter.fit_bayes(data), fitter.fit_bayes(x, z, i, c)
        np.testing.assert_allclose(got.params, arrays.params, rtol=1e-6)


def test_what_it_has_no_place_for():
    fit = sp.WeibullPH.fit_bayes
    with pytest.raises(TypeError, match="needs covariates, Z"):
        fit(sp.SurpyvalData(X, c=C))
    with pytest.raises(ValueError, match="maximum likelihood with the weig"):
        fit(sp.SurpyvalData(X, c=C, Z=Z, w=np.arange(1.0, 41)))
    with pytest.raises(ValueError, match="takes no event types"):
        e = np.where(C == 1, None, "worn")
        fit(sp.SurpyvalData(X, c=C, Z=Z, e=e))
    rows = sp.SurpyvalData(
        [3.0, 9, 8], c=[1, 0, 0], tl=[0.0, 3, 0], i=[1, 1, 2], Z=[[0.0]] * 3
    )
    with pytest.raises(ValueError, match="one row per unit"):
        fit(rows)
    # Stresses that change over a unit's life: fit(data) goes to fit_tvc,
    # which has no posterior
    stress = sp.StepSchedule.from_changepoints([0, 2], [[0.0], [1.0]])
    lives = [
        sp.ItemLifetime(k, observed=t, time_varying_covariates=stress)
        for k, t in enumerate([3.0, 5, 8, 4])
    ]
    with pytest.raises(ValueError, match="time-varying covariates"):
        fit(sp.SurpyvalData.from_items(lives))
