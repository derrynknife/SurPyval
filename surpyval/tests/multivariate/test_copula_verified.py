"""What a copula fit's ``maximum == "verified"`` claims (#1702).

"Verified" is the package's check of a maximum (principle 13): each
component of the gradient of the negative log-likelihood in the search's
scale, times ``max(|u|, 1)`` and divided by the number of rows ``n``,
below ``OPTIMUM_GTOL = 1e-4``, which puts the log-likelihood within about
``n * gtol**2`` of the maximum. It is checked here against a closed form.

A Gaussian copula whose normal margins are given already fitted has the
likelihood of the bivariate normal of the scores ``a``, ``b`` with known
moments: ``l(rho) = -n/2 log(1 - rho^2) - (Saa - 2 rho Sab + Sbb) / (2(1
- rho^2))``, with score ``dl/drho = [n rho (1 - rho^2) + Sab (1 + rho^2) -
rho (Saa + Sbb)] / (1 - rho^2)^2``. The search's scale for ``rho`` in
``(-1, 1)`` is ``u = logit((rho + 1) / 2)``, so ``drho/du = (1 - rho^2) /
2``. The maximiser is the root of the score, solved here by ``brentq``.
"""

import numpy as np
from scipy.optimize import brentq

import surpyval as sp
from surpyval import multivariate as mv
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
    # ... and what that tolerance promises in log-likelihood
    assert 0 <= ll(top) - ll(rho) <= n * OPTIMUM_GTOL**2
