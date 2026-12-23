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

_P = [1e-10, 1e-12, 1e-15, 1e-20, 1e-30, 1e-100]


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
        [GeneralizedF.mean(*args), GeneralizedF.moment(2, *args)],
        [np.exp(2.125), np.exp(4.5)],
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
    assert model.neg_ll() == pytest.approx(limit.neg_ll(), abs=1e-3)
    np.testing.assert_allclose(model.qf(0.9), limit.qf(0.9), rtol=1e-3)


@pytest.mark.parametrize("P", [1e-12, 1e-60])
def test_a_fit_level_in_p_has_the_others_wald_bounds(monkeypatch, P):
    # The density has no P there: the Hessian was singular, and no bound
    # was given. (Each search is ended where it starts: where one ends by
    # itself depends on the processor.)
    search = mle._search

    def ended(model, fun, derivatives, kept, init, args):
        found = search(model, fun, derivatives, kept, init, args)
        found.res.x = np.array(init, dtype=float)
        found.res["fun"] = float(fun(found.res.x, *args))
        return found

    monkeypatch.setattr(mle, "_search", ended)
    x = np.random.default_rng([31, 7]).uniform(1, 9, 1000)
    limit = LogNormal.fit(x)
    init = [*limit.params, 0.0, P]
    with pytest.warns(UserWarning, match="P has no standard error"):
        model = GeneralizedF.fit(x, init=init, fixed={"Q": 0.0})
    assert model.params[3] == pytest.approx(P)
    assert model.maximum == "no finite maximum"
    errors = model.standard_errors()
    np.testing.assert_allclose(errors[:2], limit.standard_errors(), rtol=1e-4)
    assert errors[2] == 0 and np.isnan(errors[3])
    np.testing.assert_allclose(
        model.quantile_cb([0.1, 0.9]), limit.quantile_cb([0.1, 0.9]), rtol=1e-4
    )
    np.testing.assert_allclose(
        model.param_cb("mu"), limit.param_cb("mu"), rtol=1e-4
    )
    np.testing.assert_allclose(model.cb([2.0]), limit.cb([2.0]), atol=1e-3)
    with pytest.warns(RuntimeWarning, match="'P' is undefined"):
        assert np.isnan(model.param_cb("P")).all()
