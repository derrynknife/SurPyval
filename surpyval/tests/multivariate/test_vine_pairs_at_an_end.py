"""
Vines with a pair-copula at the independence end of its family (a
Clayton's ``theta = 0``, a Gumbel's or Joe's 1), where a search that starts
beside the end can stay there, below the maximum, and where the pair has no
Wald variance (#2043).
"""

import warnings

import numpy as np
import pytest
from scipy.special import expit, logit
from scipy.stats import norm

import surpyval as sp
from surpyval.multivariate import (
    AMH,
    Clayton,
    Frank,
    Gaussian,
    Gumbel,
    Independence,
    Joe,
    Vine,
)
from surpyval.multivariate.parametric.copula.vine import VineCopula
from surpyval.univariate.parametric.fitters import verified_maximum


def _sample(seed, slope):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(60, 3))
    z[:, 1] += slope * z[:, 0]
    x = np.exp(0.4 * z + 2).round(4)
    return x, (rng.uniform(size=x.shape) < 0.12).astype(int)


def _fit(x, families, c=None):
    return Vine.fit(
        x,
        c=c,
        margins=[sp.LogNormal] * 3,
        families=families,
        order=[0, 1, 2],
    )


def _log_likelihood(model, theta):
    """The copula's own, at ``theta``, the margins as fitted."""
    dims = [
        model.copula._prepare_dim(model.margins[d], *model.data.dimension(d))
        for d in range(3)
    ]
    return -model.copula.neg_ll(np.asarray(theta, float), dims, model.data.n)


@pytest.mark.parametrize(
    "seed, slope, families, censored",
    [
        (30, -0.3, [[Clayton] * 2, [Clayton]], False),
        (30, -0.3, [[Clayton] * 2, [Gaussian]], False),
        # "Verified" with a pair at its end, 0.24 below the maximum
        (4, -0.3, [[Clayton] * 2, [Gaussian]], False),
        pytest.param(
            7, 0.15, [[Gumbel] * 2, [Gaussian]], True, marks=pytest.mark.slow
        ),
        pytest.param(
            17, 0.5, [[Gumbel] * 2, [Gumbel]], True, marks=pytest.mark.slow
        ),
    ],
)
def test_a_vine_is_not_left_at_a_pairs_end(seed, slope, families, censored):
    """These stopped at the end, "unverified", up to 0.31 of
    log-likelihood below points inside it, with standard errors of 0."""
    x, c = _sample(seed, slope)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = _fit(x, families, c if censored else None)
    assert model.maximum == "not proven"
    at = model.copula._at_an_end(model.params)
    assert at.sum() == 1
    np.testing.assert_array_equal(np.isnan(model.standard_errors()), at)
    # No higher a little way off, in any pair
    best = _log_likelihood(model, model.params)
    for i in range(3):
        for step in (-0.01, 0.01):
            theta = np.array(model.params)
            theta[i] += step
            if theta[i] > (model.copula.bounds[i][0] or -np.inf):
                assert _log_likelihood(model, theta) < best


def test_a_point_beside_an_end_the_likelihood_rises_off_is_no_maximum():
    """So near the end the parameter has no gradient in the search's
    coordinates, and a curvature that is rounding: a vine stopped there
    was "verified" on one processor and searched on from on another."""
    curve = np.array([[2.0, 0.3], [0.3, 1.0]])

    def neg_ll(peak, theta):
        gap = np.asarray(theta, dtype=float) - peak
        return 400.0 + 30 * float(gap @ curve @ gap)

    bounds = ((0.0, None), (None, None))
    for beside in (0.0, 5e-18, 1e-12, 1e-8, 5e-7):
        # The best of the second parameter with the first at its end
        inside = np.array([0.02, 0.5])
        at = [beside, 0.5 + 0.3 * 0.02]
        assert not verified_maximum(
            lambda t: neg_ll(inside, t), at, bounds, 60.0
        )
        # The peak past the end: the end is the maximum, and a point so
        # near it is as good (one 2.7e-9 away was "unverified" or not as
        # numpy's version had it)
        past = np.array([-0.02, 0.5])
        at = [beside, 0.5 - 0.3 * 0.02]
        assert verified_maximum(lambda t: neg_ll(past, t), at, bounds, 60.0)


def test_a_parameter_whose_own_unit_is_below_1e_6_is_not_beside_its_bound():
    """A rate of 3e-7 a unit is a maximum inside its range, and 5e-7 none,
    though both are within 1e-6 of 0."""

    def neg_ll(theta):
        share = float(theta[0]) / 3e-7
        return 60 * (share - np.log(share)) if share > 0 else np.inf

    for rate, best in ((3e-7, True), (5e-7, False), (1e-7, False)):
        got = verified_maximum(neg_ll, [rate], ((0.0, None),), 60.0)
        assert got == best

    # 6e-5 of log-likelihood an observation is 6 in all with 100,000
    def large(theta):
        return 1e5 * 0.5 * ((float(theta[0]) + 1e-8) / 1e-5) ** 2

    assert not verified_maximum(large, [1e-7], ((0.0, None),), 1e5)


def test_a_pair_beside_its_end_does_not_spoil_the_other_standard_errors():
    """A Clayton pair ended at 2.7e-9: it had a standard error of 0, and
    the next pair one of 0.0101."""
    x, c = _sample(0, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _fit(x, [[Clayton] * 2, [Gaussian]], c)
    # (on some processors the second pair was left at its end too)
    assert model.maximum == "not proven"
    assert model.copula._at_an_end(model.params).tolist() == [
        True,
        False,
        False,
    ]
    se = model.standard_errors()
    assert np.isnan(se[0])
    # The two-stage fit's covariance is a sandwich: that of the second
    # pair alone, by differences of the rows (the margins add 1.4%)
    dims = [
        model.copula._prepare_dim(model.margins[d], *model.data.dimension(d))
        for d in range(3)
    ]
    h = 1e-3
    at, up, down = (
        np.asarray(model.copula._rows_loglik(model.params + e, dims))
        for e in ([0.0, 0.0, 0.0], [0.0, h, 0.0], [0.0, -h, 0.0])
    )
    curvature = -np.sum(up - 2 * at + down) / h**2
    scores = (up - down) / (2 * h)
    alone = np.sqrt(np.sum(scores**2)) / curvature
    assert se[1] == pytest.approx(alone, rel=0.05)


@pytest.mark.parametrize("how", ["IFM", "MLE"])
@pytest.mark.parametrize("family", [Clayton, Gumbel, Joe])
def test_a_pair_at_independence_has_no_standard_error(family, how):
    """Two series: a Clayton gave 2299 (IFM) and 0.146 (MLE), its warning
    saying that there is none."""
    rng = np.random.default_rng(1)
    z = rng.normal(size=(60, 2))
    z[:, 1] -= 0.5 * z[:, 0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = family.fit(np.exp(z), margins=[sp.LogNormal] * 2, how=how)
    assert np.isnan(model.standard_errors()[0])


POINTS = np.array([[1.0, 1.0], [0.5, 2.0], [3.0, 0.4]])


@pytest.mark.parametrize("on", ["sf", "ff"])
@pytest.mark.parametrize("family", [Clayton, Gumbel, Joe])
def test_a_joint_bound_at_independence_is_the_independence_copulas(family, on):
    """All were nan: a parameter at independence is held there, and the
    bound carries the margins' uncertainty (and says so)."""
    rng = np.random.default_rng(1)
    z = rng.normal(size=(60, 2))
    z[:, 1] -= 0.5 * z[:, 0]
    margins = [sp.LogNormal] * 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        two_stage, joint = (
            family.fit(np.exp(z), margins=margins, how=how)
            for how in ("IFM", "MLE")
        )
    alone = Independence.fit(np.exp(z), margins=margins)
    with pytest.warns(UserWarning, match="ended at independence") as said:
        got = two_stage.cb(POINTS, on=on)
        of_the_joint = joint.cb(POINTS, on=on)
    assert [w.filename for w in said] == [__file__] * 2
    np.testing.assert_allclose(got, alone.cb(POINTS, on=on), rtol=1e-6)

    # The joint fit's errors are each margin's own (the information's), and
    # the probability is a product: the delta method by hand
    own = [sp.LogNormal.fit(np.exp(z[:, d])) for d in (0, 1)]
    p, var = np.ones(3), np.zeros(3)
    for d, margin in enumerate(own):

        def value(*params):
            return getattr(sp.LogNormal, on)(POINTS[:, d], *params)

        mu, sigma = margin.params
        h = 1e-5
        slope = np.array(
            [
                value(mu + h, sigma) - value(mu - h, sigma),
                value(mu, sigma + h) - value(mu, sigma - h),
            ]
        ) / (2 * h * value(mu, sigma))
        p = p * value(mu, sigma)
        var += np.einsum("ik,ij,jk->k", slope, margin.covariance(), slope)
    width = norm.ppf(0.975) * np.sqrt(var) / (1 - p)
    want = expit(logit(p)[:, None] + np.outer(width, [-1, 1]))
    np.testing.assert_allclose(of_the_joint, want, rtol=1e-4)

    # The dependence itself has no Wald bound there
    for ask in (lambda: joint.param_cb("theta"), joint.kendall_tau_cb):
        with pytest.warns(RuntimeWarning, match="is undefined"):
            assert np.isnan(ask()).all()


def test_no_joint_bound_where_only_the_dependence_was_estimated():
    """Both margins known: held at independence nothing varies, and the
    bound would be the estimate itself."""
    rng = np.random.default_rng(1)
    z = rng.normal(size=(60, 2))
    z[:, 1] -= 0.5 * z[:, 0]
    margins = [sp.LogNormal.from_params([0.0, 1.0])] * 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = Clayton.fit(np.exp(z), margins=margins)
    with pytest.warns(RuntimeWarning, match="on sf .* is undefined"):
        assert np.isnan(model.cb([[1.0, 1.0]])).all()


def test_the_ends_of_the_families():
    vine = VineCopula(
        "d", [0, 1, 2, 3], [[Clayton, Gumbel, Joe], [AMH, Frank], [Gaussian]]
    )
    inside = np.array([0.01, 1.01, 1.01, 0.99, 0.0, 0.0])
    assert not vine._at_an_end(inside).any()
    ends = np.array([1e-9, 1.0, 1 + 1e-9, 1.0, 0.0, 0.0])
    assert vine._at_an_end(ends).tolist() == [True] * 4 + [False] * 2
