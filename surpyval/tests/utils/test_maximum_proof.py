"""The ceiling on a concave function that proves a fit is its maximum
(``surpyval.utils.maximum_proof``)."""

import numpy as np
import pytest

from surpyval import Weibull
from surpyval.utils.maximum_proof import (
    PROVEN_WITHIN,
    SIZES,
    SLOPES_OFF,
    ceiling,
    concave_state,
    log_sum_exp_shortfall,
    not_below_rounding,
    prove,
)


def everywhere(_):
    return True


def poisson_like(d, rng):
    """A strictly concave function with a known top: ``b't - sum exp(A
    t)``, whose slope is 0 where ``A'exp(A t) = b``."""
    A = rng.normal(size=(4 * d, d))
    top = rng.normal(size=d)
    b = A.T @ np.exp(A @ top)

    def fun(t):
        e = np.exp(A @ t)
        return float(b @ t - e.sum()), b - A.T @ e

    def information(t):
        return (A * np.exp(A @ t)[:, None]).T @ A

    return fun, information, top


@pytest.mark.parametrize("d", [1, 2, 3, 6])
def test_the_ceiling_is_above_the_top_and_close_to_it(d):
    rng = np.random.default_rng([20261224, d])
    for _ in range(20):
        fun, information, top = poisson_like(d, rng)
        S = np.linalg.inv(np.linalg.cholesky(information(top))).T
        at = top + S @ rng.normal(size=d) * 1e-4
        short = ceiling(lambda t: fun(t)[1], at, S, everywhere)
        below = fun(top)[0] - fun(at)[0]
        assert short is not None
        assert below <= short + 1e-12
        # (a parabola's: ``far`` standard errors to the top, the points 1e-4
        # around it, and a quarter of that allowed for in each slope)
        far = np.sqrt(2 * max(below, 0.0))
        assert short < 1.01 * (far + 1e-4) * (far + 1.5e-4)


@pytest.mark.parametrize("d", [1, 2, 3, 6])
@pytest.mark.parametrize("same", [True, False])
def test_the_ceiling_stands_where_the_slopes_are_off(d, same):
    """Each slope off by as much as is allowed for, all by the same or each
    by its own: the function is still nowhere above the ceiling."""
    rng = np.random.default_rng([20261226, d, same])
    proven = 0
    for _ in range(20):
        fun, information, top = poisson_like(d, rng)
        root = np.linalg.cholesky(information(top))
        S = np.linalg.inv(root).T

        def error():
            way = rng.normal(size=d)
            return (
                root
                @ way
                * (SLOPES_OFF / d * min(SIZES) / np.linalg.norm(way))
            )

        one = error()

        def slope(t):
            return fun(t)[1] + (one if same else error())

        at = top + S @ rng.normal(size=d) * 1e-4
        short = ceiling(slope, at, S, everywhere)
        if short is not None:
            proven += 1
            assert fun(top)[0] - fun(at)[0] <= short + 1e-12
    assert proven == 20


@pytest.mark.parametrize("d", [1, 2, 4])
def test_newton_takes_a_start_away_from_the_top_there(d):
    rng = np.random.default_rng([7, d])
    for _ in range(10):
        fun, information, top = poisson_like(d, rng)
        S = np.linalg.inv(np.linalg.cholesky(information(top))).T
        # (a few standard errors away)
        start = top + 3 * S @ rng.normal(size=d)
        proof = prove(fun, information, start, everywhere)
        assert proof.holds and proof.moved
        assert fun(top)[0] - fun(proof.at)[0] <= proof.short_by + 1e-12
        assert proof.short_by <= PROVEN_WITHIN


def test_no_proof_without_a_highest_point():
    # -exp(-t) rises for ever; its slope and curvature stay as alike
    proof = prove(
        lambda t: (-float(np.exp(-t[0])), np.exp(-t)),
        lambda t: np.array([[np.exp(-t[0])]]),
        [0.0],
        everywhere,
    )
    assert not proof.holds
    # Nor where the top is on the edge of the set it is concave on
    proof = prove(
        lambda t: (-0.5 * float((t[0] + 1) ** 2), -(t + 1)),
        lambda t: np.eye(1),
        [1.0],
        lambda t: t[0] > 0,
    )
    assert not proof.holds


def test_a_covariance_that_is_wrong_gives_no_wrong_proof():
    """It only places the points: with a poor one the slopes do not agree
    with it, and the second derivative is taken instead."""
    rng = np.random.default_rng(3)
    fun, information, top = poisson_like(2, rng)
    proof = prove(fun, information, top, everywhere, 1e6 * np.eye(2))
    assert proof.holds and not proof.moved
    assert proof.short_by >= 0


def partial(Z, deaths):
    """The log partial likelihood of rows failing in order, each death
    against the rows from it on."""

    def fun(b):
        eta = Z @ b
        value, score = 0.0, np.zeros(Z.shape[1])
        info = np.zeros((Z.shape[1],) * 2)
        for i in deaths:
            w = np.exp(eta[i:] - eta[i:].max())
            mean = w @ Z[i:] / w.sum()
            spread = Z[i:] - mean
            value += eta[i] - np.log(w.sum()) - eta[i:].max()
            score += Z[i] - mean
            info += (w[:, None] * spread).T @ spread / w.sum()
        return value, score, info

    return fun


def test_one_point_bounds_a_partial_likelihood():
    """The bound of ``log_sum_exp_shortfall`` is never below what a
    search finds, from points up to a standard error away."""
    from scipy.optimize import minimize

    rng = np.random.default_rng([11, 4])
    seen = 0
    for _ in range(60):
        n, p = int(rng.integers(6, 30)), int(rng.integers(1, 4))
        Z = rng.normal(size=(n, p))
        fun = partial(Z, range(0, n - 1, 2))
        best = minimize(
            lambda b: -fun(b)[0],
            np.zeros(p),
            jac=lambda b: -fun(b)[1],
            method="BFGS",
            options={"gtol": 1e-10},
        ).x
        if np.linalg.eigvalsh(fun(best)[2]).min() < 1e-4:
            continue  # it runs off: these deaths separate the rows
        S = np.linalg.inv(np.linalg.cholesky(fun(best)[2])).T
        for far in (0.0, 1e-3, 0.03, 0.3):
            at = best + far * S @ rng.normal(size=p)
            value, score, info = fun(at)
            short = log_sum_exp_shortfall(score, info, Z, n / 2)
            if short is not None:
                seen += 1
                assert fun(best)[0] - value <= short + 1e-12
            if far <= 1e-3:
                assert short is not None and short < 1e-4
    assert seen > 120


def test_a_run_off_whose_derivatives_are_rounding_is_not_proven():
    """Far out along ``-exp(-t)`` the slope and the curvature are both
    rounding, and any ratio can come out of them."""
    Z = np.array([[0.0], [1.0]])
    assert log_sum_exp_shortfall([0.0], [[1e-15]], Z, 10) is None
    # and where they are not, their ratio says there is no top
    assert log_sum_exp_shortfall([1e-6], [[1e-6]], Z, 10) is None


@pytest.mark.parametrize("d", [1, 3])
def test_a_concave_fit_is_proven_where_it_is_and_not_moved(d):
    rng = np.random.default_rng([20261225, d])
    for _ in range(10):
        fun, information, top = poisson_like(d, rng)
        S = np.linalg.inv(np.linalg.cholesky(information(top))).T
        slope = lambda t: fun(t)[1]  # noqa: E731
        near = top + S @ rng.normal(size=d) * 1e-5
        state, gap = concave_state(slope, near, information(near))
        assert state == "verified"
        assert fun(top)[0] - fun(near)[0] <= gap + 1e-12 < 1e-6
        # (0.01 standard errors away: 5e-5 or so below the top)
        away = top + S @ np.full(d, 0.01)
        assert concave_state(slope, away, information(away)) == (
            "not proven",
            None,
        )
    flat = np.zeros((d, d))
    assert concave_state(slope, top, flat) == ("not proven", None)
    assert concave_state(slope, top * np.nan, information(top)) == (
        "not proven",
        None,
    )
    assert concave_state(slope, [], np.zeros((0, 0))) == ("verified", 0.0)


def test_a_gap_is_not_below_the_rounding_of_the_log_likelihood():
    """It said 1e-25 of log-likelihoods that are computed to 1e-13."""
    x = 1000 * np.random.default_rng(3).weibull(2.0, 5000)
    model = Weibull.fit(x)
    size = abs(model.neg_ll())
    assert model.maximum == "verified"
    assert np.finfo(float).eps * size <= model.maximum_gap <= 1e-6
    # and is still no reason to doubt a proof on a great many units
    assert not_below_rounding(1e-20, 1e12) == PROVEN_WITHIN
