"""The profile-likelihood bounds on a coefficient of the Cox frailty and
mixed-effects models (#1726), checked against their definition.

The profile at ``beta_j = b`` is the model's likelihood maximised with
``x_j b`` as an offset (Therneau & Grambsch 2000, section 9.6; Ripatti &
Palmgren 2000), and the interval is ``{b : D(b) <= chi2_1(1 - alpha)}``.

- The profile at each ``b`` is R's integrated log-likelihood of the same
  model fitted with ``offset(b * x_j)``: ``survival::coxph(... +
  frailty(id, dist = "gamma"))``'s I-likelihood (``history[[1]]$c.loglik``)
  and ``coxme``'s "Integrated" log-likelihood, recorded below as constants
  (R 4.3.3, survival 3.5.8, coxme 2.2.22, fitted with convergence
  tolerances of 1e-12, compared to 1e-6; the kidney data, ``female = sex
  == 2``).
- At ``b = 0`` the profile is the public fit without the column.
- At each end of the interval the deviance from the profile's maximum is
  the critical value. (R's deviance at these ends, from its own offset
  fits, is also the critical value, to 1e-8.) For the EM families the
  maximum is at the estimate.
"""

import warnings
from collections import Counter

import numpy as np
import pytest
from scipy.stats import chi2

import surpyval as sp
from surpyval.datasets import load_kidney
from surpyval.univariate.regression import CoxMixedEffectsModel
from surpyval.univariate.regression.frailty import _coef_profile as cp

CRIT = chi2.ppf(0.95, 1)

#: R's integrated log-likelihood with the coefficient held at each value
#: by an offset, ``(model, coefficient index, b): log-likelihood``.
R_HELD = {
    ("gamma", 0, -0.02): -183.9460650920,
    ("gamma", 0, 0.03): -183.5793122875,
    ("gamma", 1, -2.7): -183.6658402349,
    ("gamma", 1, -0.65): -183.5786707963,
    ("coxme", 0, -0.02): -183.9299195222,
    ("coxme", 0, 0.03): -183.8578259249,
    ("coxme", 1, -2.4): -183.8360538768,
    ("coxme", 1, -0.5): -183.9273086492,
    # the profile's maximum, away from the estimate (-1.35560)
    ("coxme", 1, -1.380594): -181.90282255,
}
R_FULL = {"gamma": -181.6386265262, "coxme": -181.9045189781}


def _kidney():
    df = load_kidney()
    Z = np.column_stack([df["age"], df["sex"] == 2]).astype(float)
    return df["time"], Z, 1 - df["status"], df["id"]


def _fits():
    x, Z, c, g = _kidney()
    return {
        "gamma": sp.CoxFrailty.fit(x, Z=Z, c=c, groups=g),
        "lognormal": sp.CoxFrailty.fit(
            x, Z=Z, c=c, groups=g, family="lognormal"
        ),
        "coxme": sp.CoxMixedEffects.fit(x, Z=Z, c=c, groups=g),
    }


@pytest.fixture(scope="module")
def fits():
    return _fits()


def _profile(model, j, troubles=None):
    troubles = Counter() if troubles is None else troubles
    if isinstance(model, CoxMixedEffectsModel):
        return cp.cox_me_profile(model, j, troubles)
    return cp.cox_frailty_profile(model, j, troubles)


def _top(model, name):
    # the profile's maximum the bound is measured from
    return float(model._lr_coefficients[name][1].params[0])


@pytest.mark.parametrize("key", sorted(R_HELD))
def test_the_profile_is_r_s_offset_fit(fits, key):
    kind, j, b = key
    model = fits[kind]
    assert model.log_likelihood == pytest.approx(R_FULL[kind], abs=1e-6)
    assert -_profile(model, j, Counter())(b) == pytest.approx(
        R_HELD[key], abs=1e-6
    )
    if kind == "coxme":
        # the log-normal frailty is the same model, by another fitter
        lognormal = _profile(fits["lognormal"], j)(b)
        assert -lognormal == pytest.approx(R_HELD[key], abs=1e-6)


@pytest.mark.parametrize("kind", ["gamma", "lognormal", "coxme"])
def test_at_zero_the_profile_is_the_fit_without_the_column(fits, kind):
    x, Z, c, g = _kidney()
    model = fits[kind]
    for j in (0, 1):
        other = Z[:, [1 - j]]
        if kind == "coxme":
            without = sp.CoxMixedEffects.fit(x, Z=other, c=c, groups=g)
        else:
            without = sp.CoxFrailty.fit(x, Z=other, c=c, groups=g, family=kind)
        assert -_profile(model, j, Counter())(0.0) == pytest.approx(
            without.log_likelihood, abs=1e-8
        )


@pytest.mark.parametrize("kind", ["gamma", "lognormal", "coxme"])
def test_the_ends_are_where_the_deviance_is_critical(fits, kind):
    model = fits[kind]
    for j, name in enumerate(model.parameter_names[:2]):
        held = _profile(model, j)
        lo, hi = model.param_cb(name, method="lr")
        assert lo < model.beta[j] < hi
        peak = _top(model, name)
        top = held(peak)
        # the maximum: no higher at the estimate, nor just beside it
        assert top <= held(float(model.beta[j])) + 1e-12
        for step in (-1e-3, 1e-3):
            assert top <= held(peak + step) + 1e-9
        if kind == "gamma":
            assert peak == pytest.approx(model.beta[j], abs=1e-5)
        for end in (lo, hi):
            assert 2 * (held(end) - top) == pytest.approx(CRIT, abs=1e-4)
        # one side at alpha is the two-sided end at 2 alpha
        upper = model.param_cb(
            name, alpha_ci=0.025, bound="upper", method="lr"
        )
        assert float(np.ravel(upper)[0]) == pytest.approx(hi, rel=1e-6)


def test_the_gamma_profile_peaks_at_the_fit():
    # EM's likelihood: the profile at the estimate is the fit's maximum
    model = _fits()["gamma"]
    for j in (0, 1):
        assert -_profile(model, j, Counter())(
            float(model.beta[j])
        ) == pytest.approx(model.log_likelihood, abs=1e-8)


def test_a_fixed_theta_is_held():
    x, Z, c, g = _kidney()
    model = sp.CoxFrailty.fit(x, Z=Z, c=c, groups=g, theta=0.5)
    held = _profile(model, 1)
    lo, hi = model.param_cb("coef_1", method="lr")
    top = held(_top(model, "coef_1"))
    assert top == pytest.approx(-model.log_likelihood, abs=1e-8)
    for end in (lo, hi):
        assert 2 * (held(end) - top) == pytest.approx(CRIT, abs=1e-4)


def test_a_pickled_model_keeps_the_bound(fits):
    import pickle

    model = fits["coxme"]
    lr = model.param_cb("coef_0", method="lr")
    back = pickle.loads(pickle.dumps(model))
    assert "_lr_coefficients" not in vars(back)
    np.testing.assert_allclose(back.param_cb("coef_0", method="lr"), lr)


def test_a_model_without_its_data_refuses():
    x, Z, c, g = _kidney()
    frailty = sp.CoxFrailty.fit(x, Z=Z, c=c, groups=g)
    with pytest.raises(ValueError, match="method='wald'"):
        type(frailty).from_dict(frailty.to_dict()).param_cb(
            "coef_0", method="lr"
        )
    mixed = sp.CoxMixedEffects.fit(x, Z=Z, c=c, groups=g)
    with pytest.raises(ValueError, match="method='wald'"):
        type(mixed).from_dict(mixed.to_dict()).param_cb("coef_0", method="lr")


@pytest.mark.parametrize("family", ["inverse_gaussian", "positive_stable"])
def test_the_laplace_families(family):
    x, Z, c, g = _kidney()
    with warnings.catch_warnings():
        # (the positive stable's theta is at its boundary 0 here, as it
        # warns: the coefficient's profile is then the Cox model's)
        warnings.simplefilter("ignore")
        model = sp.CoxFrailty.fit(
            x, Z=Z, c=c, groups=g, family=family, tie_method="breslow"
        )
    held = _profile(model, 1)
    lo, hi = model.param_cb("coef_1", method="lr")
    top = held(_top(model, "coef_1"))
    assert top == pytest.approx(-model.log_likelihood, abs=1e-6)
    for end in (lo, hi):
        assert 2 * (held(end) - top) == pytest.approx(CRIT, abs=1e-4)


def test_an_aliased_column_is_nan_and_the_others_are_unchanged():
    x, Z, c, g = _kidney()
    aliased = np.column_stack([Z[:, 0], 2 * Z[:, 0], Z[:, 1]])
    with pytest.warns(UserWarning):
        model = sp.CoxFrailty.fit(x, Z=aliased, c=c, groups=g)
    with pytest.warns(UserWarning, match="was not estimated"):
        assert np.isnan(model.param_cb("coef_1", method="lr")).all()
    plain = sp.CoxFrailty.fit(x, Z=Z, c=c, groups=g)
    np.testing.assert_allclose(
        model.param_cb("coef_2", method="lr"),
        plain.param_cb("coef_1", method="lr"),
        rtol=1e-6,
    )
