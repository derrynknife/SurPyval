"""The likelihood-ratio and bootstrap bounds of a Royston-Parmar model
(#1633), checked against their definitions.

A Royston-Parmar model with ``df=1`` (no internal knots) is the Weibull
on the hazard scale and the LogNormal on the normal scale (Royston &
Parmar 2002): the same likelihood, so the same profile-likelihood bounds;
and, refitted to the same case resamples, the same bootstrap. The
percentile is read at the ``(n + 1) p``-th refit, interpolated where that
is not whole; on ``n_boot = 39`` at 95% it is whole (the 1st and 39th),
so the intervals of ``log Hf`` (the model's) and ``Hf`` (the Weibull's)
are the same refits.
"""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric import RoystonParmarModel

X = np.array([12, 25, 31, 40, 48, 60, 66, 75, 90, 110, 130, 150.0])
C = np.r_[np.zeros(10, int), 1, 1]
T = np.array([30.0, 100.0])


@pytest.mark.parametrize(
    "scale, dist", [("hazard", sp.Weibull), ("normal", sp.LogNormal)]
)
def test_df_one_lr_is_the_distributions(scale, dist):
    model = sp.RoystonParmar.fit(X, C, df=1, scale=scale)
    own = dist.fit(X, C)
    for on in ("sf", "ff", "Hf"):
        np.testing.assert_allclose(
            model.cb(T, on=on, method="lr"),
            own.cb(T, on=on, method="lr"),
            rtol=1e-6,
        )
        for bound in ("lower", "upper"):
            np.testing.assert_allclose(
                model.cb(T, on=on, bound=bound, method="lr"),
                own.cb(T, on=on, bound=bound, method="lr"),
                rtol=1e-6,
            )


def test_df_one_bootstrap_is_the_weibulls():
    model = sp.RoystonParmar.fit(X, C, df=1)
    own = sp.Weibull.fit(X, C)
    kw = dict(n_boot=39, random_state=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for on in ("sf", "ff", "Hf"):
            np.testing.assert_allclose(
                model.cb(T, on=on, method="bootstrap", **kw),
                own.cb(T, on=on, method="bootstrap", **kw),
                rtol=1e-6,
            )
        np.testing.assert_allclose(
            model.cb(
                T, bound="lower", alpha_ci=0.025, method="bootstrap", **kw
            ),
            own.cb(T, bound="lower", alpha_ci=0.025, method="bootstrap", **kw),
            rtol=1e-6,
        )


def test_edges_and_refusals():
    model = sp.RoystonParmar.fit(X, C, df=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for method in ("lr", "bootstrap"):
            band = model.cb(
                [0.0, np.inf], method=method, n_boot=10, random_state=1
            )
            np.testing.assert_array_equal(band, [[1.0, 1.0], [0.0, 0.0]])
    for other in (
        RoystonParmarModel.from_dict(model.to_dict()),
        model.with_params(model.params),
    ):
        for method in ("lr", "bootstrap", "bca"):
            with pytest.raises(ValueError, match="need the data"):
                other.cb([30.0], method=method)
    with pytest.raises(ValueError, match="no exact bound"):
        model.cb([30.0], method="exact")
