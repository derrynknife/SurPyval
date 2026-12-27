"""A proportional odds model's logs far out in either tail, where the
baseline's own density, survival and distribution function are below the
normal range of doubles (#2043).

The right values are the formulas at 60 digits: with the odds of failure
``o = e^-bz F_0 / S_0``, ``f = o' / (1 + o)^2``, ``F = o / (1 + o)`` and
``S = 1 / (1 + o)``.
"""

import autograd
import numpy as np
import pytest
from scipy.optimize import approx_fprime

import surpyval as sp

mpmath = pytest.importorskip("mpmath")

mp = mpmath.mp.clone()
mp.dps = 60

_NORMAL = (lambda w: mp.ncdf(w), lambda w: mp.ncdf(-w), lambda w: mp.npdf(w))
_EXTREME = (
    lambda w: -mp.expm1(-mp.exp(w)),
    lambda w: mp.exp(-mp.exp(w)),
    lambda w: mp.exp(w - mp.exp(w)),
)
_LOGISTIC = (
    lambda w: 1 / (1 + mp.exp(-w)),
    lambda w: 1 / (1 + mp.exp(w)),
    lambda w: mp.exp(-w) / (1 + mp.exp(-w)) ** 2,
)

#: The standard law of each baseline, whether it is of the log of time, and
#: the parameters that make it that law
_BASELINES = {
    "Normal": (_NORMAL, False, (0.0, 1.0)),
    "LogNormal": (_NORMAL, True, (0.0, 1.0)),
    "Logistic": (_LOGISTIC, False, (0.0, 1.0)),
    "LogLogistic": (_LOGISTIC, True, (1.0, 1.0)),
    "Gumbel": (_EXTREME, False, (0.0, 1.0)),
    "Weibull": (_EXTREME, True, (1.0, 1.0)),
}


def _right(name, w, b):
    """``(log f, log F, log S)`` with the baseline's standard variable at
    ``w`` and the coefficient ``b``, at ``z = 1``, and the time that is."""
    (F, S, f), logged, _ = _BASELINES[name]
    t = float(np.exp(w)) if logged else w
    w = mp.log(mp.mpf(t)) if logged else mp.mpf(w)
    phi = mp.exp(mp.mpf(b))
    odds = F(w) / S(w) / phi
    slope = f(w) / S(w) ** 2 / phi / (mp.mpf(t) if logged else 1)
    logs = (
        mp.log(slope) - 2 * mp.log1p(odds),
        mp.log(odds) - mp.log1p(odds),
        -mp.log1p(odds),
    )
    return t, [float(v) for v in logs]


@pytest.mark.parametrize("name", list(_BASELINES))
@pytest.mark.parametrize("b", [0.0, 2.0, -30.0])
def test_the_logs_keep_their_digits_far_out(name, b):
    # A normal's density and distribution function are below the doubles past
    # 38.6 standard deviations, an extreme value law's density where e^w is
    # above 745, and every F_0 below e^-745: the logs were -inf there, and
    # wrong a little before
    fitter = sp.PO(getattr(sp, name))
    params = (*_BASELINES[name][2], b)
    upper = [3.0, 6.0, 6.61, 6.7]
    if name in ("Normal", "LogNormal"):
        upper += [30.0, 38.2, 38.4, 39.0, 200.0]
    # (a time of e^-1000 is 0)
    lower = [] if _BASELINES[name][1] else [-1000.0]
    for w in [*lower, -600.0, -100.0, -39.0, -38.4, -30.0, -1.0, *upper]:
        t, right = _right(name, w, b)
        found = [
            float(np.ravel(fn(t, [[1.0]], *params))[0])
            for fn in (fitter.log_df, fitter.log_ff, fitter.log_sf)
        ]
        assert found == pytest.approx(right, rel=1e-9, abs=1e-12), w


@pytest.mark.parametrize("name", ["Normal", "Weibull"])
@pytest.mark.parametrize("function", ["log_df", "log_ff"])
def test_the_slopes_far_out_are_those_of_the_logs(name, function):
    # Far times beside ordinary ones: the search needs a slope from all
    fitter = sp.PO(getattr(sp, name))
    x = {
        "Normal": np.array([-60.0, -39.0, 0.4, 20.0, 39.0]),
        "Weibull": np.exp([-300.0, -1.0, 1.0, 5.0, 6.7]),
    }[name]
    Z = np.array([[0.3], [1.0], [-1.0], [0.5], [0.1]])

    def total(p):
        return autograd.numpy.sum(getattr(fitter, function)(x, Z, *p))

    at = np.array([*_BASELINES[name][2], 0.7])
    slope = autograd.grad(total)(at)
    assert slope == pytest.approx(approx_fprime(at, total, 1e-7), rel=1e-4)
    assert np.all(np.isfinite(autograd.hessian(total)(at)))


def test_a_time_with_no_density_has_none():
    # (the start of the support: 0, not a number that was lost)
    logs = sp.WeibullPO.log_ff([0.0, 1.0], [[0.0]], 2.0, 1.5, 0.3)
    assert logs[0] == -np.inf and np.isfinite(logs[1])


def test_a_location_that_runs_off_keeps_its_likelihood():
    # Left truncated lives with a hazard that falls: the search ran to where
    # all of them are 38 standard deviations out and more, and stopped at a
    # likelihood 1.12 higher than the parameters have, "unverified"
    r = np.random.default_rng([2043, 79, 38])
    r.integers(6)
    n, k = int(r.integers(18, 61)), int(r.integers(1, 3))
    Z = np.round(np.c_[r.normal(size=n), r.uniform(0, 1, n)][:, :k], 3)
    x = 10 * r.weibull(1.8, n) * np.exp(-Z @ np.array([0.3, -0.4])[:k])
    x = np.round(x + 0.05, 4)
    tl = np.round(x * r.uniform(0.3, 0.97, n), 3)

    def right(params):
        mu, sigma, *b = (mp.mpf(float(v)) for v in params)
        total = mp.mpf(0)
        for t, entry, z in zip(x, tl, Z):
            phi = mp.exp(sum(c * mp.mpf(float(v)) for c, v in zip(b, z)))
            w, low = ((mp.mpf(float(v)) - mu) / sigma for v in (t, entry))
            odds, at_entry = (mp.ncdf(v) / mp.ncdf(-v) / phi for v in (w, low))
            slope = mp.npdf(w) / mp.ncdf(-w) ** 2 / phi / sigma
            total -= mp.log(slope) - 2 * mp.log1p(odds) + mp.log1p(at_entry)
        return float(total)

    model = sp.NormalPO.fit(x, Z, tl=tl)
    # where the search ran off to
    off = [-3.96476606e04, 3.94116999e02, -1.66501509, 1.82027889e-02]
    there = float(model.model.neg_ll(model.data, *off))
    assert there == pytest.approx(right(off), abs=1e-6)
    # It is not the best (#2400): there is an ordinary peak, 1.93 higher
    assert model.maximum == "not proven"
    assert model.neg_ll() == pytest.approx(right(model.params), abs=1e-6)
    assert there - model.neg_ll() == pytest.approx(1.92877, abs=1e-4)
