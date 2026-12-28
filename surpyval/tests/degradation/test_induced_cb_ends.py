"""The likelihood-ratio ends of ``induced_cb`` beside the conditions that hold
at an end: the deviance at its critical value, and its slope along that of the
bounded function."""

import warnings

import numpy as np
import pytest
from scipy.optimize import fsolve
from scipy.stats import chi2, norm

from surpyval.degradation import DegradationAnalysis
from surpyval.degradation._induced_lr import InducedFit


def _readings(noise):
    """Eight units read ten times (as ``small_noise`` of test_induced_cb)."""
    rng = np.random.default_rng(1)
    x = np.tile(np.arange(100.0, 1100.0, 100.0), 8)
    i = np.repeat(np.arange(8), 10)
    a = np.repeat(rng.normal(10.0, 3.0, 8), 10)
    b = np.repeat(rng.normal(0.3, 0.05, 8), 10)
    return x, a + b * x + rng.normal(0, noise, x.size), i


@pytest.mark.parametrize("noise", [3.0, 1e-3])
def test_an_end_is_where_its_conditions_hold(monkeypatch, noise):
    # With little noise the ends were up to 2e-6 short.
    kept = []
    region = InducedFit.region

    def keep(self):
        kept.append(self)
        return region(self)

    monkeypatch.setattr(InducedFit, "region", keep)
    x, y, i = _readings(noise)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = DegradationAnalysis.fit(x, y, i, threshold=450.0)
        found = norm.ppf(model.induced_cb(1200.0, on="ff"))
    fit = kept[-1]
    row = fit.design_at(np.array([1200.0]))[0]
    best, at_best = fit.neg_ll(fit.theta), fit.theta
    S = np.linalg.cholesky(np.linalg.inv(fit._hessian(at_best)))
    half = chi2.ppf(0.95, 1) / 2

    def z(w):
        return fit.z(at_best + S @ w, row[None, :])[0]

    def slope(w):
        steps = 1e-5 * np.eye(w.size)
        return np.array([(z(w + e) - z(w - e)) / 2e-5 for e in steps])

    for way, end in zip((-1.0, 1.0), found):

        def conditions(v, way=way):
            theta = at_best + S @ v[:-1]
            gap = S.T @ fit.neg_ll_grad(theta) - v[-1] * way * slope(v[:-1])
            return np.append(gap, fit.neg_ll(theta) - best - half)

        out = way * slope(np.zeros(at_best.size))
        for share in (0.25, 0.5, 0.75, 1.0):
            # (out along the way there, a shorter one first)
            if share == 0.25:
                w = out / np.linalg.norm(out) * np.sqrt(2 * half) * share
            else:
                w = w * share / (share - 0.25)
            target, half = half, half * share**2
            m = np.linalg.norm(w) / np.linalg.norm(slope(w))
            v, info, _, _ = fsolve(
                conditions, np.append(w, m), full_output=True, xtol=1e-12
            )
            assert np.max(np.abs(info["fvec"])) < 1e-8
            w, half = v[:-1], target
        assert end == pytest.approx(z(w), abs=2e-7)
