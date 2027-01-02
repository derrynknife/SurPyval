"""At ``k = 0`` a unit that entered, or was last seen alive, at 0 on the first
clock and later on the second has a combined age of 0 there, which moves with
``k``: an Exponential's log-likelihood has its slope in ``k``."""

import numpy as np
import pytest

import surpyval as sp

HOURS = np.array([11.0, 13, 4, 5, 13, 5, 7])
STARTS = np.array([3.0, 4, 4, 9, 5, 7, 0])
C = np.array([0, 0, -1, 1, 0, -1, -1])
ENTRY = np.array([0.0, 5, 0, 3, 4, 0, 0])
STARTS_AT_ENTRY = np.array([0.0, 3, 2, 4, 1, 2, 0])


def _fit():
    clock = sp.SecondaryClock(STARTS, tl=STARTS_AT_ENTRY)
    return sp.ExponentialEquivalence.fit(HOURS, clock, c=C, tl=ENTRY)


def _by_hand(rate):
    """The slope in ``k`` at ``k = 0`` and the information over ``(rate,
    k)``, from the likelihood written in ``u = rate`` and ``v = rate k``:
    each failure adds ``log(u h + v s)``, each unit found failed
    ``log(1 - exp(-(u h + v s)))`` over its width, and all but these last
    take off the hazard from their entry to their last reading."""
    width = np.column_stack([HOURS - ENTRY, STARTS - STARTS_AT_ENTRY])
    failed, found = C == 0, C == -1
    at = np.column_stack([HOURS, STARTS])[failed]
    age, H = rate * at[:, 0], rate * width[found][:, 0]
    slope = -width[~found].sum(axis=0) + (1 / age) @ at
    slope = slope + (1 / np.expm1(H)) @ width[found]
    bend = (at.T / age**2) @ at
    share = 1 / (-np.expm1(-H) * np.expm1(H))
    bend = bend + (width[found].T * share) @ width[found]
    # (u, v) = (rate, rate k): its derivatives, at k = 0
    J = np.array([[1.0, 0.0], [0.0, rate]])
    info = J.T @ bend @ J
    info[0, 1] -= slope[1]
    info[1, 0] -= slope[1]
    return rate * slope[1], info, slope[0]


def test_a_fit_at_k_0_is_the_best_and_says_so():
    model = _fit()
    assert model.k == 0.0
    slope, _, in_rate = _by_hand(model.dist_params[0])
    assert in_rate == pytest.approx(0.0, abs=1e-5)
    assert slope < 0
    assert model.maximum == "verified"
    assert model.maximum_check().status == "proven"


def test_its_covariance_is_that_of_the_likelihood():
    model = _fit()
    _, info, _ = _by_hand(model.dist_params[0])
    np.testing.assert_allclose(
        model.covariance(), np.linalg.inv(info), rtol=1e-7
    )


def test_the_answer_is_that_of_a_k_next_to_0():
    """The log-likelihood is one function up to 0: its slope there is the
    limit of those beside it."""
    from autograd import grad

    from surpyval.univariate.equivalence import _log_lik

    model = _fit()
    rate = list(model.dist_params)

    def slope(k):
        return grad(lambda kk: _log_lik(model.dist, model._data, rate, kk))(k)

    assert slope(0.0) == pytest.approx(slope(1e-9), rel=1e-6)
    assert slope(0.0) == pytest.approx(_by_hand(rate[0])[0], rel=1e-9)


@pytest.mark.parametrize("life", ["Weibull", "LogNormal", "LogLogistic"])
def test_the_other_lives_are_finite_there(life):
    from autograd import grad

    from surpyval.univariate.equivalence import _log_lik

    data = _fit()._data
    dist = getattr(sp, life)
    theta = [2.0, 0.8] if life == "LogNormal" else [9.0, 2.5]
    for j in range(2):

        def value(p, j=j):
            at = list(theta)
            at[j] = p
            return _log_lik(dist, data, at, 0.0)

        assert np.isfinite(grad(value)(theta[j]))
