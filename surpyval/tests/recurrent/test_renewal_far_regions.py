"""The regions that a renewal model's ``next_failure_*_cb(method="lr")`` looks
at with the repair held far out: their scale, and that a bound's two sides
share them."""

import warnings

import numpy as np
import pytest

from surpyval.recurrent import GeneralizedRenewal
from surpyval.tests.recurrent.test_renewal_next_failure_bounds import _kijima
from surpyval.univariate.regression import _likelihood_ratio as shared


def _model():
    rng = np.random.default_rng(2521)
    x = np.concatenate([np.cumsum(8 * rng.weibull(1.2, 5)) for _ in range(3)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return GeneralizedRenewal.fit(x, np.repeat(np.arange(3), 5))


def test_the_covariance_with_a_repair_held_is_the_inverse_information():
    model = _model()
    neg_ll, at = model._restricted_maximum(3.0, [np.array([8.0, 1.2])])
    point = np.r_[3.0, at]
    cov = model._covariance_at(point, {0})
    assert np.isnan(cov[0]).all() and np.isnan(cov[:, 0]).all()
    step = np.linalg.cholesky(cov[1:, 1:])
    for way in np.vstack([np.eye(2), -np.eye(2)]):
        # (a hundredth of a standard error: the deviance is its square)
        there = point + 0.01 * np.r_[0.0, step @ way]
        rise = 2 * (float(model._neg_ll(there)) - neg_ll)
        assert rise == pytest.approx(1e-4, rel=0.05)


def test_no_covariance_where_the_likelihood_does_not_bend_down():
    model = _model()
    # (well off the best scale and shape)
    assert model._covariance_at(np.array([3.0, 1e5, 9.0]), {0}) is None


@pytest.mark.slow
def test_a_bound_s_two_sides_look_at_the_same_regions(monkeypatch):
    # (lives whose bound lies at an infinite repair parameter)
    model = GeneralizedRenewal.fit(*_kijima("i", [5, 19], 3, 8, 8.0, 1.3, 0.4))
    seen = []
    region = shared.LikelihoodRegion

    class Counted(region):
        def __init__(self, neg_ll, params, *args, **kwargs):
            seen.append(np.asarray(params, dtype=float).tobytes())
            super().__init__(neg_ll, params, *args, **kwargs)

    monkeypatch.setattr(shared, "LikelihoodRegion", Counted)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.next_failure_qf_cb(0.5, method="lr")
    assert len(seen) > 3 and len(set(seen)) == len(seen)
