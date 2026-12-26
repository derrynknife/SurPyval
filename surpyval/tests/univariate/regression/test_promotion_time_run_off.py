"""A promotion-time cure fit with no maximum says so where its profile ends
within the rounding of the search."""

import warnings

import numpy as np
import pytest

import surpyval as sp


def test_the_profile_rises_to_a_limit_within_rounding():
    # With covariates on every parameter each group is a fit of its own. The
    # first group's is best with ``theta`` and ``alpha`` without end: a
    # Weibull of which none is cured. Near it each step gains some 1e-9.
    first = [0.55, 8.329, 11.114, 12.25, 23.409]
    other = [2.057, 2.131, 2.63, 3.838, 5.048, 7.034, 8.894, 13.341, 13.341]
    x = np.array(first + other)
    c = np.array([0, 0, 0, 0, 1] + [0] * 7 + [1, 1])
    Z = np.repeat([0.0, 1.0], [5, 9])[:, None]
    with pytest.warns(UserWarning, match="No finite maximum"):
        model = sp.WeibullPromotionTimeCure.fit(
            x, Z, c=c, covariates={"alpha": [0], "beta": [0], "theta": [0]}
        )
    assert model.maximum == "no finite maximum"
    # The limit is no worse than the Weibull with the second group's fit
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        limit = sp.Weibull.fit(first, c=c[:5])
        alone = sp.PromotionTime(sp.Weibull).fit(other, c=c[5:])
    assert model.neg_ll() == pytest.approx(
        limit.neg_ll() + alone.neg_ll(), abs=1e-6
    )
