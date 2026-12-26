"""A GeneralizedF whose two shapes are both huge: Q and P next to 0 (#2043).

Its own forms lose digits in proportion to the shapes: at P = 1e-15 and
Q = 0 the log density was 1.7 off, and at P = 1e-30 the 0.9 quantile was
91.1 for 14.02. There the functions are those of the generalised gamma, the
limit at P = 0, which at Q = 0 is the lognormal.
"""

import warnings

import autograd.numpy as anp
import numpy as np
import pytest
from autograd import grad

from surpyval import GeneralizedF, LogNormal
from surpyval.univariate.parametric.fitters import mle
from surpyval.utils.wald_maximum import wald_as_computed

_P = [1e-10, 1e-12, 1e-15, 1e-20, 1e-30, 1e-100, 1e-200, 1e-320]


@pytest.mark.parametrize("P", _P)
@pytest.mark.parametrize("name", ["log_df", "log_sf", "log_ff", "hf", "Hf"])
def test_the_functions_are_the_limits(name, P):
    x = np.exp(2.0 + 0.5 * np.linspace(-4.0, 4.0, 17))
    got = getattr(GeneralizedF, name)(x, 2.0, 0.5, 0.0, P)
    expected = getattr(LogNormal, name)(x, 2.0, 0.5)
    np.testing.assert_allclose(got, expected, rtol=1e-8)


@pytest.mark.parametrize("P", _P)
def test_the_quantiles_and_moments_are_the_limits(P):
    p = np.array([1e-12, 1e-3, 0.1, 0.5, 0.9, 0.999])
    args = (2.0, 0.5, 0.0, P)
    limit = LogNormal.qf(p, 2.0, 0.5)
    np.testing.assert_allclose(GeneralizedF.qf(p, *args), limit, rtol=1e-8)
    np.testing.assert_allclose(
        GeneralizedF.isf(1.0 - p, *args), limit, rtol=1e-4
    )
    np.testing.assert_allclose(
        [
            GeneralizedF.mean(*args),
            GeneralizedF.moment(2, *args),
            GeneralizedF.mrl(5.0, *args),
        ],
        [np.exp(2.125), np.exp(4.5), 4.627702530046],
        rtol=1e-8,
    )


def test_a_member_beside_one_with_large_shapes_keeps_its_bits():
    x = np.array([3.0, 5.0, 9.0])
    Q, P = np.array([0.0, 0.3, 1.0]), np.array([1e-20, 0.2, 1e-20])
    for name in ("log_df", "log_sf", "log_ff"):
        f = getattr(GeneralizedF, name)
        together = f(x, 2.0, 0.5, Q, P)
        alone = [f(a, 2.0, 0.5, b, c) for a, b, c in zip(x, Q, P, strict=True)]
        np.testing.assert_array_equal(together, alone)


def test_the_gradient_is_the_limits():
    x = np.array([3.0, 5.0, 20.0])

    def total(f):
        return lambda v: anp.sum(f(x, v[0], v[1], *v[2:]))

    at = np.array([2.0, 0.5])
    for name in ("log_df", "log_sf", "log_ff"):
        got = grad(total(getattr(GeneralizedF, name)))(np.r_[at, 0.0, 1e-20])
        expected = grad(total(getattr(LogNormal, name)))(at)
        np.testing.assert_allclose(got[:2], expected, rtol=1e-8)
        assert np.isfinite(got).all()


def test_the_functions_keep_the_shape_of_p():
    # (where every member is past the thresholds, too)
    P = np.array([1e-20, 1e-30])
    args = (2.0, 0.5, 0.0, P)
    x = np.array([[3.0], [5.0], [9.0]])
    for name in ("log_df", "log_sf", "log_ff", "sf", "ff", "df", "hf", "Hf"):
        f = getattr(GeneralizedF, name)
        expected = getattr(LogNormal, name)(x, 2.0, 0.5)
        assert np.shape(f(3.0, *args)) == (2,)
        np.testing.assert_allclose(f(x, *args), np.hstack([expected] * 2))
    assert np.shape(GeneralizedF.mean(*args)) == (2,)
    assert np.shape(GeneralizedF.moment(2, *args)) == (2,)
    assert np.ndim(GeneralizedF.log_df(3.0, 2.0, 0.5, 0.0, 1e-20)) == 0


@pytest.fixture(scope="module")
def level_fit():
    """A fit with Q held at 0 that climbed the density's rounding, to a
    negative log-likelihood of -1e45 (or -1e26, by the processor)."""
    x = np.random.default_rng([31, 7]).uniform(1, 9, 1000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = GeneralizedF.fit(x, fixed={"Q": 0.0})
    return model, LogNormal.fit(x)


def test_a_fit_with_q_held_at_0_ends_at_no_false_maximum(level_fit):
    model, limit = level_fit
    assert model.neg_ll() == pytest.approx(limit.neg_ll(), abs=0.04)
    np.testing.assert_allclose(model.qf(0.9), limit.qf(0.9), rtol=1e-3)


@pytest.fixture(scope="module", params=[1e-12, 1e-60, 1e-200])
def run_to_the_limit(request):
    """A fit whose searches ended where the density has no P, and the
    lognormal's. (They are ended there by hand: where one ends by itself
    depends on the processor.)"""
    x = np.random.default_rng([31, 4]).uniform(1, 9, 1000)
    limit = LogNormal.fit(x)
    at = np.array([*limit.params, 0.0, request.param])
    search = mle._search

    def ended(model, fun, derivatives, kept, init, args):
        found = search(model, fun, derivatives, kept, init, args)
        if model.dist is GeneralizedF:  # (not the fit it starts from)
            found.res.x = np.delete(model.fitting_info["transform"](at), 2)
            found.res["fun"] = float(fun(found.res.x, *args))
        return found

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mle, "_search", ended)
        with pytest.warns(UserWarning, match="P is given as 0.0001"):
            model = GeneralizedF.fit(x, fixed={"Q": 0.0})
    return model, limit


def test_a_fit_run_to_the_limit_stops_where_p_still_counts(run_to_the_limit):
    model, limit = run_to_the_limit
    np.testing.assert_allclose(model.params, [*limit.params, 0.0, 1e-4])
    assert model.maximum == "no finite maximum"
    assert 0 < model.neg_ll() - limit.neg_ll() < 0.04


def test_its_covariance_is_the_lognormals(run_to_the_limit):
    # The Hessian was singular where the search ended, and none was given.
    # (What the Wald bounds would be, but for the rule of
    # ``utils.wald_maximum``: fit the simpler law for them.)
    model, limit = run_to_the_limit
    with wald_as_computed():
        quantile, sf = model.quantile_cb([0.1, 0.9]), model.cb([2.0])
        params = {name: model.param_cb(name) for name in ("mu", "sigma")}
    np.testing.assert_allclose(
        quantile, limit.quantile_cb([0.1, 0.9]), rtol=1e-3
    )
    for name, found in params.items():
        np.testing.assert_allclose(found, limit.param_cb(name), rtol=1e-3)
    np.testing.assert_allclose(sf, limit.cb([2.0]), atol=1e-3)
    with pytest.warns(UserWarning, match="no finite maximum"):
        assert np.isnan(model.quantile_cb([0.1, 0.9])).all()


def test_its_likelihood_ratio_bounds_are_the_regions(run_to_the_limit):
    # They were nan, or infinite, from where the search ended. Both ends of
    # mu's region are at P = 0, found on a grid of P with mu and sigma
    # worked out at each: the lognormal's.
    model, limit = run_to_the_limit
    np.testing.assert_allclose(
        model.param_cb("mu", method="lr"), [1.447888, 1.518298], rtol=1e-4
    )
