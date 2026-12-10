"""Lawless's conditional (exact) intervals of the Weibull and the Gumbel
(``method="exact"``, #1639): the one-dimensional reduction against the
joint conditional density integrated in two dimensions, the equivariance
of the intervals, the Weibull against the Gumbel of its logs, and the
refusals.
"""

import numpy as np
import pytest
from scipy import integrate

import surpyval as sp
from surpyval.univariate.parametric._lawless import Conditional

X = np.array([2.1, 4.0, 5.5, 7.2, 9.0, 11.5, 14.0, 19.0])


def _joint(a, failed, r):
    """The joint conditional density of (Z1, Z2) given the ancillaries
    (Lawless 2003, section 5.2), unnormalised, as written there."""

    @np.errstate(over="ignore")
    def g(z1, z2):
        s = np.sum(np.exp(a * z2))
        return z2 ** (r - 1) * np.exp(
            z2 * a[failed].sum() + r * z1 * z2 - np.exp(z1 * z2) * s
        )

    return g


@pytest.mark.parametrize("censored", [0, 3])
def test_one_dimensional_law_is_the_joint_density_integrated(censored):
    # complete, and type II (the last three units at the 5th failure)
    x = np.sort(np.log(X[:5] if censored else X))
    x = np.r_[x, [x[-1]] * censored]
    failed = np.arange(x.size) < (5 if censored else 8)
    a = (x - x.mean()) / x.std()
    law = Conditional(a, np.ones(a.size), failed)
    g = _joint(a, failed, failed.sum())
    # (wide enough that the reference's own truncation is below 1e-8)
    lim, top = (-200.0, 15.0), 50.0
    total = integrate.dblquad(g, 1e-9, top, *lim, epsabs=0, epsrel=1e-10)[0]
    for z in (0.6, 1.0, 1.4):
        part = integrate.dblquad(g, 1e-9, z, *lim, epsabs=0, epsrel=1e-10)[0]
        np.testing.assert_allclose(law.tail_scale(z), part / total, rtol=1e-6)
        np.testing.assert_allclose(
            law.tail_scale(z, upper=True), 1 - part / total, rtol=1e-6
        )
    for z, w in ((-0.3, 0.0), (0.4, -2.25)):
        # P(Z1 - w / Z2 <= z): z1 below z + w / z2
        part = integrate.dblquad(
            g,
            1e-9,
            12.0,
            lim[0],
            lambda z2: z + w / z2,
            epsabs=0,
            epsrel=1e-10,
        )[0]
        np.testing.assert_allclose(
            law.tail_quantile(z, w), part / total, rtol=1e-6
        )


def test_weibull_is_the_gumbel_of_its_logs():
    weibull, gumbel = sp.Weibull.fit(X), sp.Gumbel.fit(np.log(X))
    np.testing.assert_allclose(
        np.log(weibull.param_cb("alpha", method="exact")),
        gumbel.param_cb("mu", method="exact"),
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        1 / weibull.param_cb("beta", method="exact")[::-1],
        gumbel.param_cb("sigma", method="exact"),
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        np.log(weibull.quantile_cb([0.1, 0.6], method="exact")),
        gumbel.quantile_cb([0.1, 0.6], method="exact"),
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        weibull.cb([3.0, 10.0], method="exact"),
        gumbel.cb(np.log([3.0, 10.0]), method="exact"),
        rtol=1e-8,
    )


def test_intervals_are_equivariant():
    model, scaled = sp.Weibull.fit(X), sp.Weibull.fit(7.0 * X)
    np.testing.assert_allclose(
        7.0 * model.param_cb("alpha", method="exact"),
        scaled.param_cb("alpha", method="exact"),
        rtol=1e-8,
    )
    np.testing.assert_allclose(
        model.param_cb("beta", method="exact"),
        scaled.param_cb("beta", method="exact"),
        rtol=1e-8,
    )


def test_ff_bounds_invert_the_quantile_bounds():
    model = sp.Weibull.fit(X)
    ff = model.cb(6.0, on="ff", alpha_ci=0.1, method="exact")
    np.testing.assert_allclose(
        model.quantile_cb(ff[0], alpha_ci=0.05, bound="upper", method="exact"),
        6.0,
        rtol=1e-8,
    )
    np.testing.assert_allclose(
        model.quantile_cb(ff[1], alpha_ci=0.05, bound="lower", method="exact"),
        6.0,
        rtol=1e-8,
    )
    out = model.cb([np.nan, 0.0, np.inf], on="ff", method="exact")
    assert np.isnan(out[0]).all()
    np.testing.assert_array_equal(out[1:], [[0, 0], [1, 1]])


@pytest.mark.parametrize("bound", ["two-sided", "lower", "upper"])
def test_shapes_are_the_lr_bounds_shapes(bound):
    model = sp.Weibull.fit(X)
    for call in (
        lambda m: model.param_cb("alpha", bound=bound, method=m),
        lambda m: model.cb([3.0, 6.0], bound=bound, method=m),
        lambda m: model.cb(3.0, bound=bound, method=m),
        lambda m: model.quantile_cb([[0.2, 0.6]], bound=bound, method=m),
    ):
        assert np.shape(call("exact")) == np.shape(call("lr"))


def test_refusals():
    model = sp.Weibull.fit(X)
    for call, match in (
        (lambda: model.mean_cb(method="exact"), "the mean"),
        (lambda: model.mrl_cb(2.0, method="exact"), "both parameters"),
        (lambda: model.cb(2.0, on="hf", method="exact"), "hazard"),
    ):
        with pytest.raises(ValueError, match=match + ".*method="):
            call()
    type_i = sp.Weibull.fit(np.r_[X[:6], 20.0], [0] * 6 + [1], [1] * 6 + [3])
    with pytest.raises(ValueError, match="type I.*approximate.*method='lr'"):
        type_i.param_cb("beta", method="exact")
    fixed = sp.Weibull.fit(X, fixed={"alpha": 9.0})
    with pytest.raises(ValueError, match="built with one fixed"):
        fixed.param_cb("beta", method="exact")


def test_far_tail_and_small_levels():
    model = sp.Weibull.fit(X)
    # Hf and sf are formed from log Hf, not from ff after it rounds to 1
    Hf = model.cb(60.0, on="Hf", method="exact")
    sf = model.cb(60.0, on="sf", method="exact")
    assert np.all(np.isfinite(Hf)) and np.all(sf > 0)
    np.testing.assert_allclose(sf, np.exp(-Hf[::-1]))
    # each tail is integrated on its own: a small level is resolved
    for alpha_ci in (1e-6, 1e-12):
        low, high = model.param_cb("beta", alpha_ci=alpha_ci, method="exact")
        wider = model.param_cb("beta", alpha_ci=10 * alpha_ci, method="exact")
        assert low < wider[0] < wider[1] < high


def test_a_fixed_scale_of_a_one_parameter_family_is_known():
    model = sp.Exponential.fit(X, fixed={"failure_rate": 0.1})
    with pytest.raises(ValueError, match="so it is known"):
        model.param_cb("failure_rate", method="exact")
