"""Likelihood-ratio bounds of recurrent-event models whose search stopped
short of the end, each beside an answer worked out here."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import chi2

import surpyval as sp
from surpyval.recurrent import MusaOkumoto, ProportionalIntensityARA

CRIT = chi2.ppf(0.95, 1)

# -- #2470: a count that two searches from the fit left at 9.02 -------------

#: The failures of two systems, and when each was last watched
_FAILED = (
    [900, 20210, 36120, 38760, 76080, 76090, 79200, 108330]
    + [116520, 125870, 129030, 161990, 179270, 187400, 189870],
    [1720, 3970, 22830, 31910, 49900, 77000, 95170, 104110, 133910],
)
_WATCHED = (195169.59493497838, 135632.37130005442)


@pytest.mark.parametrize("t", [20000.0, 50000.0, 78000.0, 100000.0])
def test_the_upper_end_of_a_count(t):
    """The mean count of a Musa-Okumoto process is ``log(1 + b t) / a``: for a
    count ``m`` at ``t`` the one left free is ``b``, and the largest ``m``
    whose best ``b`` the data allow is the bound."""
    x = np.r_[_FAILED[0], _WATCHED[0], _FAILED[1], _WATCHED[1]]
    i = np.repeat([0, 1], [16, 10])
    c = (np.isin(x, _WATCHED)).astype(int)
    model = MusaOkumoto.fit(x, i=i, c=c)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lower, upper = np.ravel(model.cif_cb([t], method="lr"))

    failed, ends = np.r_[_FAILED], np.array(_WATCHED)

    def neg_ll(log_b, m):
        """With the count at ``t`` (or, without, the best ``a``)."""
        b = np.exp(log_b)
        counts = np.sum(np.log1p(b * ends))
        a = np.log1p(b * t) / m if m else counts / failed.size
        rates = np.log(b) - np.log(a) - np.log1p(b * failed)
        return float(counts / a - np.sum(rates))

    def least(m=None):
        found = [
            minimize(
                lambda u: neg_ll(u[0], m), [v], method="Nelder-Mead", tol=1e-11
            ).fun
            for v in (-18.0, -12.0, -9.0)
        ]
        return min(found)

    best = least()
    assert 2 * (least(upper) - best) == pytest.approx(CRIT, abs=1e-4)
    assert 2 * (least(lower) - best) == pytest.approx(CRIT, abs=1e-4)
    assert lower < model.cif([t]) < upper


# -- #2498: the best repair effect jumps from one end to the other ----------


@pytest.fixture(scope="module")
def repaired():
    x = (
        [0.759, 19.635, 32.633, 35.987, 40.472, 42.209, 49.296, 53.508]
        + [3.658, 22.784, 28.593, 38.668, 44.538, 48.873, 52.256]
        + [6.758, 9.18, 16.334]
        + [11.669, 16.778, 19.441, 19.872, 30.902, 41.492, 53.028, 64.109]
        + [1.195, 5.797, 14.37]
        + [25.861, 38.152, 88.557, 92.415, 94.435, 105.614]
        + [2.041, 14.426, 37.053, 40.512, 40.703, 63.525, 66.762, 83.208]
        + [87.426]
        + [2.107, 4.328, 19.432, 20.362, 22.488, 25.04]
        + [16.131, 29.766, 42.174, 47.425, 56.626, 76.76, 84.585, 93.825]
        + [3.625, 6.58, 15.817, 17.304, 31.385, 32.483, 36.447, 37.245]
        + [13.05, 19.303, 19.509, 20.848, 26.156, 45.345, 47.31, 48.615]
        + [58.584]
        + [0.649, 4.247, 12.501, 16.371, 22.933, 42.891, 56.827, 57.469, 63.1]
    )
    size = [8, 7, 3, 8, 3, 6, 9, 6, 8, 8, 9, 9]
    unit = np.repeat(np.arange(12), size)
    c = np.zeros(len(x), dtype=int)
    c[np.cumsum(size) - 1] = 1
    level = [0.18, -1.69, -0.63, -0.9, 0.82, 0.39, 0.47, 1.16]
    level += [-0.36, -1.31, 0.15, -2.08]
    kind = [0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1]
    Z = np.column_stack([level, kind])[unit]
    return ProportionalIntensityARA.fit(
        x, Z, i=unit, c=c, dist=sp.Weibull, m=1
    )


def _deviance_at(model, j, value, rho):
    """The least deviance with parameter ``j`` at ``value`` and the repair
    effect, the first parameter, at ``rho``."""
    at = np.array(model._mle_values(), dtype=float)
    at[j], at[0] = value, rho
    free = [k for k in range(at.size) if k not in (0, j)]

    def neg_ll(u):
        theta = at.copy()
        theta[free] = u
        value = model._neg_ll(theta) if theta[1:3].min() > 0 else np.inf
        return value if np.isfinite(value) else 1e9

    u = at[free]
    for _ in range(3):
        u = minimize(
            neg_ll, u, method="Nelder-Mead", options={"fatol": 1e-9}
        ).x
    return 2 * (neg_ll(u) - model._neg_ll(model._mle_values()))


def test_a_repair_effect_at_its_other_end(repaired):
    """The fit has repairs that renew (an effect of 1). An ``alpha`` of 6.3 is
    allowed with repairs that do nothing (0), and the walk down from the fit,
    at 1 all the way, ended at 8.426."""
    model = repaired
    names = list(model.parameter_names)
    assert model._mle_values()[0] == pytest.approx(1.0, abs=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lower, upper = model.param_cb("alpha", method="lr")
    j = names.index("alpha")
    at_ends = [_deviance_at(model, j, lower, rho) for rho in (0.0, 1.0)]
    assert at_ends[0] == pytest.approx(CRIT, abs=1e-4)
    assert at_ends[1] > 10.0
    # (between the two at the other end)
    beside = minimize_scalar(
        lambda rho: _deviance_at(model, j, upper, rho),
        bounds=(0.0, 1.0),
        method="bounded",
    ).fun
    assert beside == pytest.approx(CRIT, abs=1e-4)
    assert (lower, upper) == pytest.approx((6.26109, 15.03165), rel=1e-5)
