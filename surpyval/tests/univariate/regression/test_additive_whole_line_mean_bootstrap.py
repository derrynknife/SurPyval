"""The bootstrap and BCa bounds on the mean of an additive hazards model
whose baseline is on the whole line (Gumbel, Logistic, Normal).

Its mean is ``int_0^inf S(t) dt`` less the area under ``F`` before 0,
where the hazard is ``h_0(t) + beta'Z`` and ``F`` is 0 below the time
its cumulative hazard reaches 0 (the model's support starts there). The
bootstrap read each refit's mean as ``int_0^inf S(t) dt`` alone, which
is ``nan`` on the whole line, so both bounds were ``[nan, nan]``, with no
warning (GumbelAH) or only the refits' own. Each refit's mean is now
``mean()``'s, as the Wald bound reads it. A refit whose additive hazard
turns negative before 0 (``beta'Z < 0``, where ``h_0`` dies away) is no
distribution and has no mean: it is left out, and counted in one
warning.

The reference is independent of the package's mean: each refit's mean
by direct numerical integration of the hazard written out from scipy's
baseline, its percentile (and BCa) interval formed from those values.
"""

import warnings

import numpy as np
import pytest
from scipy import stats
from scipy.integrate import quad
from scipy.optimize import brentq

from surpyval._bootstrap import (
    bca_interval,
    jackknife_acceleration,
    jackknife_draws,
    percentile_interval,
)
from surpyval.tests.conformance.registry import CASES
from surpyval.tests.conformance.registry_families import fitted
from surpyval.univariate.regression import _bootstrap

# The baselines' log survival, in surpyval's parametrisation (Gumbel is
# the smallest-extreme value distribution).
LOGSF = {
    "GumbelAH": stats.gumbel_l.logsf,
    "LogisticAH": stats.logistic.logsf,
    "NormalAH": stats.norm.logsf,
}
N_BOOT, SEED = 12, 1


def _mean(name, params, z):
    """The mean life at the constant covariate row ``z``, by quadrature:
    ``nan`` where the hazard ``h_0 + beta'z`` turns negative (``beta'z <
    0``: ``h_0`` dies away before 0)."""
    mu, sigma = params[:2]
    bz = float(np.dot(params[2:], z))
    if bz < 0:
        return np.nan

    def H(t):
        return bz * t - LOGSF[name](t, mu, sigma)

    with np.errstate(over="ignore"):
        upper = quad(
            lambda t: np.exp(-H(t)), 0, np.inf, epsabs=1e-13, epsrel=1e-12
        )[0]
    # F is 0 below t0, where H reaches 0 before 0; above it 1 - exp(-H)
    lo = -1.0
    while H(lo) > 0:
        lo *= 2
    t0 = brentq(H, lo, 0.0, xtol=1e-14) if H(0.0) > 0 else 0.0
    below = quad(
        lambda t: -np.expm1(-H(t)), t0, 0.0, epsabs=1e-13, epsrel=1e-12
    )[0]
    return upper - below


def _case(name):
    (case,) = [c for c in CASES if c.name == name]
    return case, fitted(case), np.asarray(case.Z, dtype=float)[0]


@pytest.mark.parametrize("name", sorted(LOGSF))
def test_the_reference_mean_is_the_models(name):
    _, model, z = _case(name)
    np.testing.assert_allclose(
        _mean(name, model.params, z), model.mean(z), rtol=1e-9
    )


@pytest.mark.parametrize("name", sorted(LOGSF))
def test_bootstrap_bound_on_the_mean_is_the_refits_interval(name):
    _, model, z = _case(name)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = model.mean_cb(
            z, method="bootstrap", n_boot=N_BOOT, random_state=SEED
        )
    fits = _bootstrap.refits(model, N_BOOT, SEED)
    assert all(not np.any(f.center) for f in fits.draws.fits)
    means = np.array([_mean(name, p, z) for p in fits.params])
    kept = means[~np.isnan(means)]
    assert 2 * (means.size - kept.size) <= means.size
    want = percentile_interval(kept, 0.05, "two-sided", model.mean(z))
    np.testing.assert_allclose(got, want, rtol=1e-8)
    assert np.all(np.isfinite(got)) and got[0] < model.mean(z) < got[1]
    said = [str(w.message) for w in caught if "have no mean" in str(w.message)]
    if kept.size < means.size:
        assert len(said) == 1, said
        assert said[0].startswith(
            "mean_cb(method='bootstrap'): {} of the {} bootstrap refits have "
            "no mean at 1 of the 1 covariate rows".format(
                means.size - kept.size, means.size
            )
        )
        assert "Use rmst_cb(tau, Z)" in said[0]
    else:
        assert not said


@pytest.mark.parametrize("name", sorted(LOGSF))
def test_bca_bound_on_the_mean_is_the_refits_bca_interval(name):
    _, model, z = _case(name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = model.mean_cb(z, method="bca", n_boot=N_BOOT, random_state=SEED)
    fits = _bootstrap.refits(model, N_BOOT, SEED)
    means = np.array([_mean(name, p, z) for p in fits.params])
    jack, weights = jackknife_draws(
        _bootstrap.resampling(model),
        lambda f: np.array([_mean(name, f.params, z)]),
        _bootstrap._jackknife(model),
    )
    jk = ~np.isnan(jack[:, 0])
    a = jackknife_acceleration(jack[jk], weights[jk])
    d = ~np.isnan(means)
    want = bca_interval(means[d], model.mean(z), a[0], 0.05)
    np.testing.assert_allclose(got, want, rtol=1e-8)
    assert np.all(np.isfinite(got))


def test_a_mean_not_defined_at_the_estimate_has_a_nan_bound_said_so():
    # Centred at the data's mean, GumbelAH's baseline is where the
    # additive hazard of the first covariate row turns negative: mean()
    # is nan there (with its own warning), and so is the bound, said in
    # one warning.
    import surpyval as sp

    case, _, z = _case("GumbelAH")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.GumbelAH.fit(**case.data(), center=True)
        assert np.isnan(model.mean(z))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = model.mean_cb(z, method="bootstrap", n_boot=6, random_state=1)
    assert np.all(np.isnan(got))
    said = [
        str(w.message)
        for w in caught
        if str(w.message).startswith("mean_cb(method='bootstrap')")
    ]
    assert len(said) == 1, said
    assert "the mean is not defined at the estimate itself" in said[0]
