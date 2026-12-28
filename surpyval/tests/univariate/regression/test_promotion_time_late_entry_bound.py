"""The likelihood-ratio bounds on a coefficient of ``PromotionTimeCure`` with
late entry, beside the profile worked out directly.

As in ``PromotionTime`` (test_promotion_time_late_entry_bound.py of the
parametric tests), the search over the others runs far out where the
likelihood is level, and the bound was given as infinite."""

import warnings

import numpy as np
import pytest
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import chi2

import surpyval as sp
from surpyval._likelihood_ratio import precision

pytestmark = pytest.mark.skipif(
    not precision.available(),
    reason="mpmath is not installed (pip install surpyval[precision])",
)

# (failures, covariate, entries); the upper end was infinite in the first,
# the lower one in the second
SAMPLES = {
    "upper": (
        [1.8, 0.2, 4.4, 3.1, 3.7, 3.1, 0.6, 5.3, 1.2, 1.4, 2.0, 1.5],
        [0.1, 0.9, 1.1, 0.7, 0.4, -1.6, -0.9, 0.1, -0.6, 1.1, 2.2, -0.2],
        [1.2, 0.0, 0.1, 0.9, 2.8, 0.8, 0.4, 2.9, 0.5, 0.2, 1.0, 0.9],
    ),
    "lower": (
        [1.5, 4.4, 2.2, 7.9, 5.2, 10.7, 8.3, 0.3, 9.5, 0.3, 1.8, 28.0],
        [-0.1, 0.4, -1.2, -0.6, 1.2, 0.2, -0.4, -1.0, -0.3, -1.1, -1.1, 1.1],
        [0.7, 3.0, 0.7, 4.7, 1.6, 6.2, 4.9, 0.1, 1.7, 0.2, 0.9, 22.3],
    ),
}


def _least(b, x, z, tl):
    """The least negative log-likelihood at a coefficient ``b``. The hazard is
    ``A exp(b z - rate x)`` with ``A = theta rate``, whose best value is the
    failures over what their hazards sum to per unit of it, which leaves the
    rate; at a rate of 0 it is the plain Exponential's."""
    n = x.size

    def at(log_rate):
        rate = np.exp(log_rate)
        total = np.sum(
            np.exp(b * z - rate * tl) * -np.expm1(-rate * (x - tl)) / rate
        )
        return -(n * np.log(n / total) - n + np.sum(b * z - rate * x))

    grid = np.linspace(-25, 3, 113)
    values = [at(v) for v in grid]
    k = int(np.argmin(values))
    around = (grid[max(k - 1, 0)], grid[min(k + 1, 112)])
    found = minimize_scalar(
        at, bounds=around, method="bounded", options={"xatol": 1e-10}
    )
    return min(found.fun, values[k])


def _bounds(x, z, tl, level):
    def profile(b):
        return _least(b, x, z, tl)

    best = minimize_scalar(profile, bounds=(-5, 5), method="bounded")
    most = best.fun + chi2.ppf(level, 1) / 2
    return [
        brentq(lambda b: profile(b) - most, best.x, best.x + side)
        for side in (-5, 5)
    ]


@pytest.mark.parametrize("name", SAMPLES)
def test_both_ends_are_those_of_the_profile(name):
    x, z, tl = (np.array(v) for v in SAMPLES[name])
    with warnings.catch_warnings():
        # (the fit says that theta runs on)
        warnings.simplefilter("ignore")
        model = sp.PromotionTimeCure(sp.Exponential).fit(
            x, Z=z[:, None], tl=tl
        )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = model.param_cb("theta_coef_0", method="lr")
    np.testing.assert_allclose(got, _bounds(x, z, tl, 0.95), rtol=1e-3)


@pytest.mark.parametrize(
    "name", ["Exponential", "Weibull", "Gamma", "LogNormal"]
)
def test_the_likelihood_at_50_digits_is_its_own(name):
    x, z, tl = (np.array(v) for v in SAMPLES["upper"])
    law = getattr(sp, name)
    x = np.column_stack([x, x])
    x[3, 1] += 1.0
    c = np.array([0, 1, -1, 2, 0, 0, 0, 0, 0, 0, 1, 0])
    n = np.arange(1, 13)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitter = sp.PromotionTimeCure(law)
        model = fitter.fit(
            x,
            Z=np.column_stack([z, z**2]),
            c=c,
            n=n,
            tl=tl,
            tr=x[:, 1] + 5.0,
            covariates={"theta": [0, 1], law.parameter_names[0]: [0]},
        )
    mp = precision.mpmath
    k = len(law.parameter_names)
    params = [1.7, 0.6][:k] if name != "Exponential" else [0.3]
    params += [1.3, 0.2, -0.4, 0.1]
    exact = model.model._lr_mp_neg_ll(model.data)
    with mp.workdps(precision.DIGITS):
        value = float(exact([mp.mpf(v) for v in params]))
    plain = float(model.model.neg_ll(model.data, *params))
    assert value == pytest.approx(plain, rel=1e-11)


def test_it_has_one_with_late_entry_only():
    x, z, tl = (np.array(v) for v in SAMPLES["upper"])
    # (six units still running, long after the last failure)
    x, z, tl = (np.append(v, v[:6]) for v in (x, z, tl))
    c = np.repeat([0, 1], [12, 6])
    x[12:] = 30.0
    fitter = sp.PromotionTimeCure(sp.Exponential)
    for entry, has in ((tl, True), (0 * tl, False), (None, False)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = fitter.fit(x, Z=z[:, None], c=c, tl=entry)
        assert (model.model._lr_mp_neg_ll(model.data) is not None) is has
