"""An additive hazards model at ``t = 0``, and just after, at the covariate
means of a centred fit (#2014).

The means worked out again differ from the kept centre in the last bit, so
``beta'(Z - center)`` is about -1e-17 there, not 0. On a baseline whose
hazard starts at 0 that read as a negative hazard, and ``sf(0)`` was
``nan`` for about half of the fits; so was ``sf(0.1)`` of a LogNormal
baseline, whose hazard is still smaller than the rounding there.
"""

import warnings

import numpy as np
import pytest

import surpyval as sp

# What each function is at 0 on a baseline whose hazard starts at 0
AT_0 = {"sf": 1.0, "ff": 0.0, "Hf": 0.0, "hf": 0.0, "df": 0.0}


def _fit(name, seed):
    rng = np.random.default_rng(seed)
    Z = rng.uniform(0, 2, (200, 2))
    x = 100 * rng.weibull(2, 200) * np.exp(-0.3 * Z[:, 0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = getattr(sp, name).fit(x, Z, center=True)
    return model, Z


@pytest.mark.parametrize("name", ["WeibullAH", "LogNormalAH"])
def test_the_functions_at_0_at_the_covariate_means(name):
    rounded = 0
    # (the rounding can be up too: a hazard of 1e-17)
    slack = 1e-15
    for seed in range(8):
        model, Z = _fit(name, seed)
        beta = model.params[model.k_dist :]
        for row in (Z.mean(axis=0), np.array([z.mean() for z in Z.T])):
            rounded += (row - model.center) @ beta < 0
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                for fname, want in AT_0.items():
                    got = getattr(model, fname)(0.0, row)
                    assert want <= got <= want + slack, fname
                assert model.qf(0.0, row) == 0.0
    # (the rows the rounding made nan are among them)
    assert rounded >= 4


def test_the_other_times_asked_with_0_keep_their_values():
    model, Z = _fit("WeibullAH", 0)
    x = np.array([0.0, 1.0, 20.0, 80.0])
    for row in (Z.mean(axis=0), Z[0]):
        for fname in AT_0:
            f = getattr(model, fname)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                np.testing.assert_array_equal(f(x, row)[1:], f(x[1:], row))


def test_a_hazard_negative_by_more_than_rounding_stays_nan():
    model, _ = _fit("WeibullAH", 0)
    beta = model.params[model.k_dist :]
    # 1e-9 below 0 at t = 0, where the rounding error is about 1e-17
    row = model.center - 1e-9 * beta / (beta @ beta)
    for fname in AT_0:
        with pytest.warns(RuntimeWarning, match="1 of the 1 queried"):
            assert np.isnan(getattr(model, fname)(0.0, row))


def _centre_and_means(name, seeds=8):
    """Each fit with its centre, and with the covariate means worked out
    again in two ways."""
    for seed in range(seeds):
        model, Z = _fit(name, seed)
        for row in (Z.mean(axis=0), np.array([z.mean() for z in Z.T])):
            yield model, np.asarray(model.center), row


@pytest.mark.parametrize("name", ["WeibullAH", "LogNormalAH", "GammaAH"])
def test_just_after_0_the_functions_are_those_at_the_centre(name):
    t = np.array([1e-6, 1e-3, 0.1, 50.0])
    for model, centre, row in _centre_and_means(name):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for fname in AT_0:
                f = getattr(model, fname)
                # (the rounding is about 1e-17 in the hazard)
                np.testing.assert_allclose(
                    f(t, row), f(t, centre), rtol=1e-12, atol=1e-15
                )


@pytest.mark.parametrize("on", ["sf", "ff", "Hf", "hf", "df"])
def test_the_wald_bounds_just_after_0(on):
    # LogNormalAH: nan at 1e-3 and 0.1. Read at the rounded row, a bound on
    # the hazard would be -4e-18
    seen = 0
    for model, centre, row in _centre_and_means("LogNormalAH"):
        # The ages at which the rounding makes the hazard negative (just
        # above it, the bound carries the rounding, as it did)
        rounding = (row - centre) @ model.params[model.k_dist :]
        t = np.array([0.0, 1e-3, 0.1])
        t = t[model.hf(t, centre) + rounding < 0]
        if not t.size:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            want = model.cb(t, centre, on=on)
            got = model.cb(t, row, on=on)
        np.testing.assert_allclose(got, want, rtol=1e-9)
        seen += np.isfinite(got).all() and (got >= 0).all()
    assert seen >= 3


@pytest.mark.parametrize("name", ["NormalAH", "GumbelAH", "LogisticAH"])
def test_a_quantile_far_before_0_is_the_centres(name):
    # On the whole line the hazard is that small far before 0. Where the
    # rounding made it nan, the quantile is the baseline's own
    p, seen = 1e-30, 0
    for model, centre, row in _centre_and_means(name, 20):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            q, want = model.qf(p, row), model.qf(p, centre)
        assert not np.isnan(q).any()
        seen += bool(np.allclose(q, want, rtol=1e-12))
    assert seen >= 4


def test_a_row_with_an_effect_of_its_own_is_not_the_centre():
    # The covariates of this row cancel an exponential's rate, so its hazard
    # is 0 to rounding, not the baseline's
    model, _ = _fit("ExponentialAH", 0)
    beta = model.params[1:]
    rate = float(model.params[0])
    row = model.center - np.nextafter(rate, 1) * beta / (beta @ beta)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        h = model.hf(5.0, row)
    assert np.isnan(h) or abs(h) < 1e-12 * rate
