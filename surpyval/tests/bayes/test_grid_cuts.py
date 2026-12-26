"""The Bayesian grid where a prior cuts the posterior off (#2235)."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.bayes.engines.grid import (
    GridError,
    lattice_quantile,
    run_grid,
)
from surpyval.bayes.fitting import build_bound, check_summary

X = [360, 372, 378, 502, 505] + [528] * 12
C = [0] * 5 + [1] * 12
U = sp.Uniform.from_params
LN = sp.LogNormal.from_params


def by_quadrature(
    x,
    c,
    alpha,
    beta,
    times,
    log_prior=lambda la: 0.0 * la,
    log_prior_beta=lambda b: 0.0 * b,
):
    """The posterior mean of a Weibull's ``ff`` at ``times``: an even sum
    over log alpha (Gauss-Legendre points where ``alpha`` has ends) and
    Gauss-Legendre points over beta."""
    g, w = np.polynomial.legendre.leggauss(200)
    b = beta[0] + 0.5 * (g + 1) * (beta[1] - beta[0])
    if alpha is None:
        la, wa = np.linspace(0.0, 30.0, 6001), np.ones(6001)
    else:
        a = alpha[0] + 0.5 * (g + 1) * (alpha[1] - alpha[0])
        la, wa = np.log(a), w
    A, B = np.meshgrid(la, b, indexing="ij")
    lp = log_prior(A) + log_prior_beta(B)
    for xi, ci in zip(x, c):
        z = np.log(xi) - A
        lp = lp - np.exp(B * z)
        if ci == 0:
            lp = lp + np.log(B) + B * z
    p = np.exp(lp - lp.max()) * wa[:, None] * w
    p = p / p.sum()
    return np.array(
        [np.sum(p * -np.expm1(-np.exp(B * (np.log(t) - A)))) for t in times]
    )


def test_the_default_grid_is_right_where_a_uniform_prior_ends_it():
    model = sp.Weibull.fit_bayes(
        X, c=C, priors={"alpha": LN([6.13, 0.83]), "beta": U([0.56, 7.15])}
    )
    times = [70.0, 390.0, 2600.0]
    right = np.array([0.00109285, 0.0986092, 0.9984890])
    # (the values above are this sum's: a normal on log alpha)
    again = by_quadrature(
        X,
        C,
        None,
        (0.56, 7.15),
        times,
        lambda la: -0.5 * ((la - 6.13) / 0.83) ** 2,
    )
    np.testing.assert_allclose(again, right, rtol=5e-6)
    np.testing.assert_allclose(model.ff(times), right, rtol=1e-3)


def test_two_uniform_priors_that_end_the_posterior():
    # (the grid did not reach its accuracy, and refused)
    alpha, beta = (300.0, 900.0), (1.0, 6.0)
    model = sp.Weibull.fit_bayes(
        X, c=C, priors={"alpha": U(alpha), "beta": U(beta)}
    )
    times = [70.0, 390.0, 2600.0]
    right = by_quadrature(X, C, alpha, beta, times)
    np.testing.assert_allclose(model.ff(times), right, rtol=1e-3)


@pytest.mark.parametrize("beta", [(1.4, 1.6), (1.49, 1.51)])
def test_a_prior_narrower_than_the_grids_cells(beta):
    # (refused, and nan with no warning)
    model = sp.Weibull.fit_bayes(
        [100, 120, 300],
        c=[0, 0, 1],
        priors={"alpha": LN([5.5, 1.0]), "beta": U(beta)},
    )
    times = [30.0, 200.0, 900.0]
    right = by_quadrature(
        [100, 120, 300],
        [0, 0, 1],
        None,
        beta,
        times,
        lambda la: -0.5 * (la - 5.5) ** 2,
    )
    np.testing.assert_allclose(model.ff(times), right, rtol=1e-3)


def test_a_prior_with_an_end_on_one_side():
    # (0.025% out; and no numpy warning of the side without an end)
    x, c = [100, 120, 300], [0, 0, 1]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.Weibull.fit_bayes(
            x,
            c=c,
            priors={
                "alpha": LN([5.5, 1.0]),
                "beta": sp.Exponential.from_params([1.0], gamma=1.0),
            },
        )
    times = [100.0, 200.0, 900.0]
    # (past 40 this prior has e**-39 left)
    right = by_quadrature(
        x,
        c,
        None,
        (1.0, 40.0),
        times,
        lambda la: -0.5 * (la - 5.5) ** 2,
        lambda b: -b,
    )
    np.testing.assert_allclose(model.ff(times), right, rtol=1e-4)


def test_one_parameter_cut_off_at_both_ends():
    a, b = 0.003, 0.008
    model = sp.Exponential.fit_bayes(
        [100, 120, 300], c=[0, 0, 1], priors={"failure_rate": U([a, b])}
    )
    g, w = np.polynomial.legendre.leggauss(60)
    rate = a + 0.5 * (g + 1) * (b - a)
    p = w * rate**2 * np.exp(-520 * rate)
    right = np.sum(p * -np.expm1(-50 * rate)) / p.sum()
    assert model.ff(50.0) == pytest.approx(right, rel=1e-6)
    # no draw is past the prior's ends (to the cells' own width)
    draws = model.posterior.draws(20000, random_state=1)
    assert draws.min() > a - 1e-6 and draws.max() < b + 1e-6


def test_a_posterior_that_dies_off_before_the_cut_is_as_it_was():
    x = sp.Weibull.random(60, 100, 3, random_state=1)
    data = sp.SurpyvalData(x=x)
    bound = build_bound(
        sp.Weibull,
        data,
        {"alpha": LN([4.5, 1.0]), "beta": U([0.1, 20.0])},
        False,
        False,
        False,
        None,
    )
    np.testing.assert_allclose(bound.cuts()[1], np.log([0.1, 20.0]))
    assert np.all(np.isinf(bound.cuts()[0]))

    def log_post(phi):
        # (a normal about log(100) and log(3))
        z = (phi - np.log([100.0, 3.0])) / [0.05, 0.1]
        return bound.log_prior(phi) - 0.5 * np.sum(z**2, axis=1)

    mode, cov = np.log([100.0, 3.0]), np.diag([0.05, 0.1]) ** 2
    summary = check_summary(sp.Weibull, bound)
    plain = run_grid(log_post, mode, cov, summary)
    cut = run_grid(log_post, mode, cov, summary, cuts=bound.cuts())
    assert np.array_equal(plain.phi, cut.phi)
    assert np.array_equal(plain.log_w, cut.log_w)
    assert np.array_equal(plain.cell, cut.cell)


def test_an_intervals_end_next_to_a_cut():
    # The default grid passed its own check at once and gave 15.5979, 0.7%
    # out, where a finer one gives 15.493
    from scipy.special import log_ndtr

    x, c = np.array([32.252, 7.165, 32.57452]), np.array([0, 0, 1])
    m, s = 3.1889, 1.2323968811869341
    a, b = 0.030863, 19.8485
    model = sp.LogNormal.fit_bayes(
        x,
        c=c,
        priors={"mu": sp.Normal.from_params([m, s]), "sigma": U([a, b])},
    )
    # sigma's density at the middles of 4,000 even cells, mu summed out
    mu = np.linspace(m - 10 * s, m + 10 * s, 1001)[:, None]
    width = (b - a) / 4000
    sigma = a + width * (np.arange(4000) + 0.5)
    lp = -0.5 * ((mu - m) / s) ** 2
    for t, censored in zip(np.log(x), c):
        z = (t - mu) / sigma
        lp = lp + (log_ndtr(-z) if censored else -0.5 * z**2 - np.log(sigma))
    p = np.exp(lp - lp.max()).sum(axis=0)
    below = np.concatenate([[0.0], np.cumsum(p)]) / p.sum()
    right = np.interp([0.025, 0.975], below, a + width * np.arange(4001))
    assert right[1] == pytest.approx(15.4928, abs=2e-4)
    off = np.abs(model.param_cri("sigma") - right)
    assert np.all(off < 1e-3 * (right[1] - right[0])), off


@pytest.mark.parametrize("points", [43, 61, 121, 241])
def test_a_point_on_the_cut_is_the_only_last_one(points):
    # Where the peak is at the prior's end the grid's middle point is on the
    # cut, 1 cell from the one before, or a hair less by rounding: both were
    # taken as the last point, and a cell was counted twice
    from surpyval.bayes.engines.grid import _cut_cells, _lattice, grid_u_of

    half = grid_u_of(6.0)
    u, step = _lattice(np.array([-half]), np.array([half]), points, False)
    for cut in ([-np.inf, 0.0], [0.0, np.inf]):
        _, _, weight = _cut_cells(
            u, step, np.zeros(1), np.eye(1), np.array([cut])
        )
        # the cells on one side of the middle, and the first one's half
        assert weight.sum() == pytest.approx(0.5 * (points - 1) + 0.5)


def test_a_grid_that_its_check_does_not_see_is_not_passed():
    # A ridge narrower than a cell: the first grid has a line of points on it,
    # and the second, half a cell away, none. Their summaries, a number and
    # none, were taken for equal
    def log_post(phi):
        on_it = np.abs(phi[:, 1]) < 1e-3
        return np.where(on_it, -0.5 * phi[:, 0] ** 2, -np.inf)

    def summary(phi, w, shape):
        return lattice_quantile(phi, w, [0.025, 0.5, 0.975], shape).T

    with pytest.raises(GridError, match="one has no point in the posterior"):
        run_grid(log_post, np.zeros(2), np.eye(2), summary)
