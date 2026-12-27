"""A fit with ``center=True`` is one of the covariates less their means, so
a coefficient that those cannot determine is aliased, on a family with no
intercept as on one that has it: a constant column, and an indicator of each
of two groups. It was judged on the covariates as given, and the two
coefficients were returned wherever the search stopped.
"""

import warnings

import numpy as np
import pytest

import surpyval as sp

FITTERS = {
    "ExponentialAH": sp.ExponentialAH,
    "WeibullPH": sp.WeibullPH,
    # (with no intercept)
    "WeibullAH": sp.WeibullAH,
    "GammaAH": sp.GammaAH,
    "AH(Rayleigh)": sp.AH(sp.Rayleigh),
    "LogNormalPH": sp.PH(sp.LogNormal),
    "GammaPO": sp.PO(sp.Gamma),
}


def _two_groups():
    # 32 lives, the last 12 of a group that fails a little sooner
    rng = np.random.default_rng(3)
    group = np.repeat([0.0, 1.0], [20, 12])
    x = np.round(8 * rng.weibull(2.0, 32) * np.where(group, 0.8, 1), 2) + 0.01
    return x, group


def _fit(fitter, x, Z, **kwargs):
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        model = fitter.fit(x, Z, **kwargs)
    said = [str(w.message) for w in said]
    return model, [text for text in said if "cannot be estimated" in text]


def _same(model, alone, kept):
    """``model`` is the fit ``alone`` on its columns ``kept``."""
    at = [*range(alone.k_dist), *(alone.k_dist + j for j in kept)]
    np.testing.assert_allclose(
        model.params[at], alone.params, rtol=1e-6, atol=1e-12
    )
    assert model.neg_ll() == pytest.approx(alone.neg_ll(), rel=1e-12)
    np.testing.assert_allclose(
        model.covariance()[np.ix_(at, at)], alone.covariance(), rtol=1e-5
    )
    assert model.k == alone.k and model.maximum == alone.maximum


@pytest.mark.parametrize("name", list(FITTERS))
def test_an_indicator_of_each_of_two_groups(name):
    x, group = _two_groups()
    Z = np.column_stack([group == 0, group == 1]).astype(float)
    model, said = _fit(FITTERS[name], x, Z, center=True)
    alone, _ = _fit(FITTERS[name], x, Z[:, :1], center=True)
    assert list(model.aliased) == [1] and np.isnan(model.params[-1])
    _same(model, alone, [0])
    (only,) = said
    assert only.startswith("Covariate column(s) 1 of Z cannot be estimated")
    np.testing.assert_allclose(
        model.sf(5.0, Z[[0, -1]]), alone.sf(5.0, Z[[0, -1], :1]), rtol=1e-6
    )


@pytest.mark.parametrize("name", list(FITTERS))
def test_a_constant_column(name):
    x, group = _two_groups()
    Z = np.column_stack([np.ones(len(x)), group])
    model, said = _fit(FITTERS[name], x, Z, center=True)
    alone, _ = _fit(FITTERS[name], x, Z[:, 1:], center=True)
    assert list(model.aliased) == [0]
    _same(model, alone, [1])
    assert len(said) == 1 and "they are constant (" in said[0]


@pytest.mark.parametrize("name", ["WeibullAH", "AH(Rayleigh)", "LogNormalPH"])
def test_the_same_columns_are_estimated_where_the_baseline_is_at_0(name):
    # h_0(x) + b is no hazard of these families: the likelihood is higher
    # with both columns than with one
    x, group = _two_groups()
    Z = np.column_stack([group == 0, group == 1]).astype(float)
    model, said = _fit(FITTERS[name], x, Z)
    alone, _ = _fit(FITTERS[name], x, Z[:, :1])
    assert not list(model.aliased) and np.all(np.isfinite(model.params))
    assert not said
    assert model.neg_ll() < alone.neg_ll() - 0.01


def test_columns_far_from_0_are_estimated_about_their_means():
    # Two unrelated covariates near 1e9: as given they are one column, to
    # the last digits, but not about their means, which is all that the
    # model sees
    x, _ = _two_groups()
    near = np.random.default_rng(5).integers(-4, 5, (len(x), 2)) * 1.0
    model, said = _fit(sp.WeibullAH, x, near + 1e9, center=True)
    there, _ = _fit(sp.WeibullAH, x, near, center=True)
    assert not list(model.aliased) and not said
    np.testing.assert_allclose(model.params, there.params, rtol=1e-4)


@pytest.mark.parametrize("name", ["WeibullAH", "LogNormalPH"])
def test_time_varying_covariates(name):
    # Each life in two rows, its covariates changing between them
    x, group = _two_groups()
    rng = np.random.default_rng(8)
    i = np.repeat(np.arange(len(x)), 2)
    xl = np.column_stack([0 * x, x / 2]).ravel()
    xr = np.column_stack([x / 2, x]).ravel()
    c = np.tile([1, 0], len(x))
    on = rng.integers(0, 2, len(i)) * 1.0
    Z = np.column_stack([on, 1 - on, np.repeat(group, 2)])
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        model = FITTERS[name].fit_tvc(i, xl, xr, c, Z, center=True)
        alone = FITTERS[name].fit_tvc(i, xl, xr, c, Z[:, [0, 2]], center=True)
    assert list(model.aliased) == [1]
    assert sum("cannot be estimated" in str(w.message) for w in said) == 1
    _same(model, alone, [0, 2])
