"""What a copula fit's ``maximum == "verified"`` claims (#1702).

"Verified" is the package's check of a maximum (principle 13): each
component of the gradient of the negative log-likelihood in the check's
scale (``verified_maximum``), times ``max(|u|, 1)`` and divided by the
number of rows ``n``, below ``OPTIMUM_GTOL = 1e-4``. To second order a
point with statistic ``s`` is ``n s^2 / (2h)`` below the maximum in
log-likelihood, ``h`` the curvature per row in the same scaled units, so a
point that passes is within ``n gtol^2 / (2h)``. Both are checked here
against a closed form.

A Gaussian copula whose normal margins are given already fitted has the
likelihood of the bivariate normal of the scores ``a``, ``b`` with known
moments: ``l(rho) = -n/2 log(1 - rho^2) - (Saa - 2 rho Sab + Sbb) / (2(1
- rho^2))``, with score ``dl/drho = [n rho (1 - rho^2) + Sab (1 + rho^2) -
rho (Saa + Sbb)] / (1 - rho^2)^2``. The search's scale for ``rho`` in
``(-1, 1)`` is ``u = logit((rho + 1) / 2)``, so ``drho/du = (1 - rho^2) /
2`` (``verified_maximum``'s logit between the two bounds; the search
itself runs in another scale). The maximiser is the root of the score,
solved here by ``brentq``; there the curvature in ``rho`` is ``N'(rho) /
(1 - rho^2)^2``, ``N`` the score's numerator.
"""

import numpy as np
import pytest
from scipy.optimize import brentq

import surpyval as sp
from surpyval import multivariate as mv
from surpyval.multivariate import AMH, Gaussian, Joe
from surpyval.univariate.parametric.fitters import OPTIMUM_GTOL


def test_the_ifm_copula_stage_is_verified_to_the_package_tolerance():
    rng = np.random.default_rng(1636)
    z = rng.multivariate_normal([10, 20], [[4, 3], [3, 9]], size=40)
    margins = [sp.Normal.fit(z[:, j]) for j in range(2)]
    model = mv.Gaussian.fit(z, margins=margins)
    assert model.maximum == "verified"

    a, b = (
        (z[:, j] - margins[j].params[0]) / margins[j].params[1]
        for j in range(2)
    )
    n = a.size
    saa, sbb, sab = np.sum(a * a), np.sum(b * b), np.sum(a * b)

    def ll(rho):
        return -n / 2 * np.log1p(-rho * rho) - (saa - 2 * rho * sab + sbb) / (
            2 * (1 - rho * rho)
        )

    def score(rho):
        return (
            n * rho * (1 - rho * rho)
            + sab * (1 + rho * rho)
            - rho * (saa + sbb)
        ) / (1 - rho * rho) ** 2

    top = brentq(score, -1 + 1e-9, 1 - 1e-9, xtol=1e-15)
    rho = float(model.params[0])

    # The check's statistic, in its own scale: the gradient of -l in u
    u = np.log1p(rho) - np.log1p(-rho)
    statistic = abs(score(rho) * (1 - rho * rho) / 2) * max(abs(u), 1) / n
    assert statistic < OPTIMUM_GTOL
    gap = ll(top) - ll(rho)
    assert 0 <= gap <= n * OPTIMUM_GTOL**2

    # What the tolerance promises: the gap is n s^2 / (2h) to second
    # order (the third-order term is of relative order |u - u_top|, about
    # 5e-5 here), so s < gtol bounds it by n gtol^2 / (2h).
    numerator_slope = n * (1 - 3 * top * top) + 2 * sab * top - (saa + sbb)
    curvature_rho = -numerator_slope / (1 - top * top) ** 2
    u_top = np.log1p(top) - np.log1p(-top)
    h = curvature_rho * ((1 - top * top) / 2) ** 2 * max(abs(u_top), 1) ** 2
    h /= n
    np.testing.assert_allclose(gap, n * statistic**2 / (2 * h), rtol=1e-3)
    assert gap < n * OPTIMUM_GTOL**2 / (2 * h)


@pytest.mark.parametrize("seed", [24, 101, 1313])
def test_1814_a_fit_a_rounding_inside_a_closed_bound_is_on_it(seed):
    """The likelihood of these pairs is highest at the AMH's theta = 1,
    and the search stops a few units in the last place inside it, where
    rounding makes the likelihood no lower than on it. No difference can
    be taken there: every standard error was nan, the margins' too."""
    rng = np.random.default_rng(seed)
    z = rng.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], size=30)
    model = AMH.fit(np.exp(z), margins=[sp.LogNormal] * 2)
    assert model.params[0] == 1.0
    assert model.maximum == "verified"
    errors = model.standard_errors(margins=True)
    assert np.isnan(errors[0]) and np.all(errors[1:] > 0)


def test_1814_only_a_bound_as_likely_is_moved_to():
    def rounding(theta):  # as likely at 1, but for the rounding
        return 80.0 + (1e-13 if theta[0] == 1.0 else 0.0)

    def lower(theta):  # less likely at 1
        return 80.0 + (1e-9 if theta[0] == 1.0 else 0.0)

    for inside in (1 - 4.4e-16, 1 - 1e-14, 1 - 1e-9):
        theta = np.array([inside])
        assert AMH._onto_closed_bounds(theta, rounding)[0] == 1.0
        assert AMH._onto_closed_bounds(theta, lower)[0] == inside
    # further inside it is left where it is
    assert AMH._onto_closed_bounds(np.array([1 - 1e-7]), rounding)[0] < 1
    # and an open bound is not moved to
    near = np.array([1 - 1e-12])
    assert Gaussian._onto_closed_bounds(near, rounding)[0] == near[0]


@pytest.mark.parametrize("seed", [0, 1, 4])
def test_1814_a_joint_fit_at_independence_has_the_margins_own_errors(seed):
    """Negatively dependent pairs take a Joe to its bound, theta = 1, the
    independence copula: a joint fit is then the two univariate fits, and
    so are its margins' standard errors. A rounding inside the bound they
    were up to three times too large, and theta had one."""
    rng = np.random.default_rng(seed)
    z = rng.multivariate_normal([0, 0], [[1, -0.3], [-0.3, 1]], size=40)
    x = np.exp(z)
    # (it warns that it is at independence, or that it is not verified)
    with pytest.warns(UserWarning):
        model = Joe.fit(x, margins=[sp.LogNormal] * 2, how="MLE")
    assert model.params[0] == 1.0
    alone = [
        np.sqrt(np.diag(sp.LogNormal.fit(x[:, d]).covariance()))
        for d in (0, 1)
    ]
    errors = model.standard_errors(margins=True)
    assert np.isnan(errors[0])
    np.testing.assert_allclose(errors[1:], np.concatenate(alone), rtol=1e-3)
