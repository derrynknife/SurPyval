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

import copy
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
from surpyval.tests.univariate.regression import (
    test_additive_hazards_boundary as boundary,
)
from surpyval.univariate.regression import _bootstrap
from surpyval.utils.no_maximum import BootstrapRefitWarning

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


def _centred(name):
    import surpyval as sp

    case, _, _ = _case(name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return getattr(sp, name).fit(**case.data(), center=True)


def _just_inside(model):
    """The row ``[0, z]`` at which ``beta'(Z - center)`` is 5.56e-4: the
    mean is defined at the estimate, and not at many refits. (Row [0, 1.8]
    of NormalAH before #2190 moved the fit.)"""
    b, mid = np.asarray(model.params[2:]), np.asarray(model.center)
    return np.array([0.0, mid[1] + (5.56e-4 + b[0] * mid[0]) / b[1]])


# Rows of the centred fits where the mean is defined at the estimate
# (beta'(Z - center) >= 0); at NormalAH's some of the 12 refits have none.
CENTRED_ROWS = [("NormalAH", None), ("GumbelAH", [1.0, 1.5])]


@pytest.mark.parametrize("name, z", CENTRED_ROWS)
def test_a_centred_refits_mean_is_read_at_its_own_baseline_point(name, z):
    # Each refit centres its covariates at its own resample's mean: its
    # mean is at beta'(Z - its center), not the estimate's.
    model = _centred(name)
    z = _just_inside(model) if z is None else np.asarray(z)
    assert np.isfinite(model.mean(z))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = model.mean_cb(
            z, method="bootstrap", n_boot=N_BOOT, random_state=SEED
        )
        bca = model.mean_cb(z, method="bca", n_boot=N_BOOT, random_state=SEED)
    fits = _bootstrap.refits(model, N_BOOT, SEED)
    assert all(np.any(f.center) for f in fits.draws.fits)

    def mean(f):
        return _mean(name, f.params, z - np.asarray(f.center, float))

    est = _mean(name, model.params, z - np.asarray(model.center, float))
    np.testing.assert_allclose(est, model.mean(z), rtol=1e-9)
    means = np.array([mean(f) for f in fits.draws.fits])
    d = ~np.isnan(means)
    assert 2 * (means.size - d.sum()) <= means.size
    want = percentile_interval(means[d], 0.05, "two-sided", est)
    np.testing.assert_allclose(got, want, rtol=1e-8)
    jack, weights = jackknife_draws(
        _bootstrap.resampling(model),
        lambda f: np.array([mean(f)]),
        _bootstrap._jackknife(model),
    )
    jk = ~np.isnan(jack[:, 0])
    a = jackknife_acceleration(jack[jk], weights[jk])
    np.testing.assert_allclose(
        bca, bca_interval(means[d], est, a[0], 0.05), rtol=1e-8
    )


@pytest.fixture(scope="module")
def stopped():
    """The centred NormalAH fit that stops at the boundary of its support,
    with its 60 refits. Each test takes a copy of its own."""
    with pytest.MonkeyPatch.context() as patch:
        boundary.stop_at_the_support_boundary(patch)
        model = _centred("NormalAH")
        kept = _bootstrap.refits(model, 60, SEED)
    return model, kept


@pytest.mark.parametrize("method", ["bootstrap", "bca"])
def test_past_half_the_refusal_names_the_restricted_mean(
    method, monkeypatch, stopped
):
    # NormalAH centred at Z = [0, 1.8], the fit and its refits as they stop
    # where they meet the boundary of the support (#2190; at the maxima no
    # more than half were seen to lack a mean where the estimate has one):
    # mean() is defined, but more than half of 60 refits have no mean
    # there. The likelihood-ratio bound on this mean is refused and a
    # centred fit's Wald bound is unreliable, so the refusal names rmst_cb
    # alone.
    boundary.stop_at_the_support_boundary(monkeypatch)
    model, z, n_boot = copy.copy(stopped[0]), np.array([0.0, 1.8]), 60
    model._bootstrap_refits = {(n_boot, SEED): copy.copy(stopped[1])}
    assert np.isfinite(model.mean(z))
    fits = _bootstrap.refits(model, n_boot, SEED)
    lacking = sum(
        np.isnan(_mean("NormalAH", f.params, z - np.asarray(f.center, float)))
        for f in fits.draws.fits
    )
    assert 2 * lacking > n_boot
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = model.mean_cb(z, method=method, n_boot=n_boot, random_state=SEED)
    assert np.all(np.isnan(got))
    refused = [
        str(w.message)
        for w in caught
        if issubclass(w.category, BootstrapRefitWarning)
        and "is refused" in str(w.message)
    ]
    assert len(refused) == 1, refused
    assert refused[0].startswith(
        "The bootstrap bound on the mean at covariate row 0 is refused "
        f"(nan): {lacking} of the {n_boot} kept refits lack it"
    )
    assert "Use rmst_cb(tau, Z)" in refused[0]
    assert "method='wald'" not in refused[0]
    assert "method='lr'" not in refused[0]
    # (the row past half is the refusal's to say, not the counting
    # warning's)
    assert not [w for w in caught if "have no mean" in str(w.message)]


def test_one_refit_without_a_mean_is_said_in_the_singular():
    # LogisticAH at Z = [1, 0.2]: 1 of 12 refits has no mean.
    _, model, _ = _case("LogisticAH")
    z = np.array([1.0, 0.2])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.mean_cb(z, method="bootstrap", n_boot=N_BOOT, random_state=SEED)
    said = [
        w
        for w in caught
        if str(w.message).startswith("mean_cb(method='bootstrap')")
    ]
    assert len(said) == 1
    assert issubclass(said[0].category, BootstrapRefitWarning)
    assert str(said[0].message).startswith(
        "mean_cb(method='bootstrap'): 1 of the 12 bootstrap refits has no "
        "mean at 1 of the 1 covariate rows"
    )
