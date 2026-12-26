"""A promotion-time cure fit with no maximum says so where its profile ends
within the rounding of the search."""

import warnings

import numpy as np
import pytest

import surpyval as sp

# (the ages, those of units still running last, and which group has none)
FITS = {
    "a": (
        ([0.55, 8.329, 11.114, 12.25, 23.409], 1),
        ([2.057, 2.131, 2.63, 3.838, 5.048, 7.034, 8.894] + 2 * [13.341], 2),
        0,
    ),
    "b": (
        ([0.224, 1.733, 2.832, 7.746, 12.413, 12.756], 1),
        (
            [3.643, 3.871, 4.822, 6.448, 6.959, 7.113, 7.968] + 16 * [8.687],
            16,
        ),
        0,
    ),
    "c": (
        (
            [0.394, 0.42, 1.403, 2.567, 2.698, 3.897, 4.103, 6.112]
            + 7 * [8.873],
            7,
        ),
        (
            [0.311, 2.021, 3.251, 4.679, 6.835, 10.122, 11.421, 13.876]
            + 10 * [14.425],
            10,
        ),
        1,
    ),
}


@pytest.mark.parametrize("name", FITS)
def test_the_profile_rises_to_a_limit_within_rounding(name):
    # With covariates on every parameter each group is a fit of its own. One
    # group's is best with ``theta`` and ``alpha`` without end: a Weibull of
    # which none is cured. Near it each step gains some 1e-9.
    *groups, runs = FITS[name]
    sizes = [len(ages) for ages, _ in groups]
    c = [
        np.r_[np.zeros(len(a) - k), np.ones(k)].astype(int) for a, k in groups
    ]
    Z = np.repeat([0.0, 1.0], sizes)[:, None]
    x = np.concatenate([ages for ages, _ in groups])
    with pytest.warns(UserWarning, match="No finite maximum"):
        model = sp.WeibullPromotionTimeCure.fit(
            x,
            Z,
            c=np.concatenate(c),
            covariates={"alpha": [0], "beta": [0], "theta": [0]},
        )
    assert model.maximum == "no finite maximum"
    # The limit is no worse than the Weibull with the other group's fit
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        limit = sp.Weibull.fit(groups[runs][0], c=c[runs])
        alone = sp.PromotionTime(sp.Weibull).fit(
            groups[1 - runs][0], c=c[1 - runs]
        )
    assert model.neg_ll() == pytest.approx(
        limit.neg_ll() + alone.neg_ll(), abs=1e-6
    )
