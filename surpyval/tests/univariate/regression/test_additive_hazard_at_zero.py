"""An additive hazards model at ``t = 0`` and the covariate means of a
centred fit (#2014).

The means worked out again differ from the kept centre in the last bit, so
``beta'(Z - center)`` is about -1e-17 there, not 0. On a baseline whose
hazard starts at 0 that read as a negative hazard, and ``sf(0)`` was
``nan`` for about half of the fits.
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
