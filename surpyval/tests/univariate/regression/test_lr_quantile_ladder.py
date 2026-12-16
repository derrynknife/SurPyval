"""A WeibullAH's likelihood-ratio lower bound on ``qf(0.95)`` at extreme
levels (#1864).

The bound is the least 0.95 quantile (at the covariates ``[0, 0.1]``)
over the likelihood-ratio region; the region's extreme lies on the
model's support (the hazard at an observed failure falls to 0 there).
A bound must move out as the level shrinks; where the search cannot
establish the extreme it must say so. On ``dev`` the 9e-11 bound was
7.67467, inside the region and above the 1e-10 bound, with no warning.

The references are the first crossings of the profile of the quantile,
walked down from the estimate with each point's answer the next one's
start (continuation): ``alpha`` solved in closed form from ``H(q) =
-log 0.05``, ``H(t) = (t / alpha)**beta + t (0.1 coef_2)``, and the
negative log-likelihood (the model's own) minimised over ``beta``,
``coef_1`` and ``coef_2`` by Nelder-Mead from the previous point and two
starts drawn about it, the crossing bisected to 1e-9 of it and checked
by 24 starts more on each side (deviance at most 6e-8 from the critical
value). No minimiser of the package is used; the values hold to the
optimiser's tolerance, about 1e-8 of the bound, on every platform.
"""

import warnings

import numpy as np
import pytest

from surpyval.tests.conformance import registry as reg

#: The reference's first crossings, two-sided (``alpha_ci``: lower bound)
REFERENCE = {
    1e-9: 8.112660690,
    1e-10: 7.671670747,
    9e-11: 7.652477901,
    1e-12: 6.904287083,
}


@pytest.mark.slow
def test_weibull_ah_quantile_bound_is_the_extreme_or_warns():
    case = reg.CASE_BY_NAME["WeibullAH"]
    found = {}
    for alpha_ci in REFERENCE:
        model = case.fit(case.data())
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cb = model.quantile_cb(
                np.array([0.95]), case.Z[4:5], alpha_ci=alpha_ci, method="lr"
            )
        warned = any("did not converge" in str(w.message) for w in caught)
        found[alpha_ci] = (float(np.asarray(cb).reshape(-1)[0]), warned)
    for alpha_ci, (value, warned) in found.items():
        # Never inside the region's extreme without saying so; and never
        # beyond it (to the reference's tolerance)
        assert value >= REFERENCE[alpha_ci] * (1 - 1e-7)
        if not warned:
            assert value == pytest.approx(REFERENCE[alpha_ci], rel=1e-7)
    settled = [found[a][0] for a in REFERENCE if not found[a][1]]
    assert np.all(np.diff(settled) <= 0)
