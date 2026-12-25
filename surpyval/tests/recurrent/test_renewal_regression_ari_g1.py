"""``ARI`` and the G1 process with covariates:
``ProportionalIntensityARI`` and ``ProportionalIntensityG1Renewal``.

The checks are independent of the code under test: the likelihoods written
out item by item from their definitions (ARI's with the reduced intensity
integrated numerically), the models they reduce to, finite differences, and
simulation from known parameters by samplers written here. Seeds, sizes
and tolerances were set before the results were seen.
"""

import json
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq, minimize

import surpyval
from surpyval import (
    PH,
    Exponential,
    Gamma,
    LogNormal,
    Normal,
    Rayleigh,
    Weibull,
    WeibullPH,
)
from surpyval.recurrent import (
    ARI,
    HPP,
    CoxLewis,
    CrowAMSAA,
    Duane,
    GeneralizedOneRenewal,
    GoelOkumoto,
    ProportionalIntensityARA,
    ProportionalIntensityARI,
    ProportionalIntensityG1Renewal,
    ProportionalIntensityHPP,
    ProportionalIntensityNHPP,
    RenewalRegressionModel,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway
from surpyval.utils.recurrent_utils import handle_xicn

ARIS = [
    pytest.param(ProportionalIntensityARI, {"m": 1}, id="ari1"),
    pytest.param(ProportionalIntensityARI, {"m": 2}, id="ari2"),
    pytest.param(ProportionalIntensityARI, {"m": np.inf}, id="ari_inf"),
]
G1 = pytest.param(ProportionalIntensityG1Renewal, {}, id="g1")
BOTH = [ARIS[1], G1]
BASELINES = [
    pytest.param(CrowAMSAA, [9.0, 1.8], id="CrowAMSAA"),
    pytest.param(Duane, [1.7, 0.03], id="Duane"),
    pytest.param(CoxLewis, [-3.0, 0.08], id="CoxLewis"),
    pytest.param(HPP, [0.2], id="HPP"),
]


def reduction(intensities, rho, m):
    """The reduction after failures with these baseline intensities."""
    back = intensities[::-1][: int(min(m, len(intensities)))]
    return rho * sum((1 - rho) ** j * lam for j, lam in enumerate(back))


def next_ari(now, R, ratio, energy, alpha, shape):
    """The next failure after ``now`` of a power law reduced by ``R``."""

    def short(t):
        grown = (t / alpha) ** shape - (now / alpha) ** shape
        return ratio * (grown - R * (t - now)) - energy

    end = now + 1.0
    while short(end) < 0:
        end += end
    return brentq(short, now, end, xtol=1e-12)


def simulate(which, restoration, beta, items, seed, close=30.0, m=1):
    """Histories to ``close`` of items with standard normal covariates,
    one gap at a time from the definitions: an ARI on the power law
    ``(t / 10)**2``, or a G1 on Weibull(10, 2) gaps. An item is watched
    no further than its 12th failure (the gaps of a deteriorating G1 can
    add up to less than ``close``, after which it has no more)."""
    rng = np.random.default_rng(seed)
    beta = np.asarray(beta, dtype=float)
    alpha, shape = 10.0, 2.0
    x, Z, i, c = [], [], [], []
    for item in range(items):
        z = rng.normal(size=beta.size)
        ratio = np.exp(z @ beta)
        now, past = 0.0, []
        while True:
            energy = rng.exponential()
            if which == "ari":
                R = reduction(past, restoration, m)
                t = next_ari(now, R, ratio, energy, alpha, shape)
            else:
                stretch = (1 + restoration) ** len(past)
                t = now + stretch * alpha * (energy / ratio) ** (1 / shape)
            censored = t > close
            now = close if censored else t
            x.append(now)
            Z.append(z)
            i.append(item)
            c.append(int(censored))
            past.append(shape / alpha * (now / alpha) ** (shape - 1))
            if censored or len(past) == 12:
                break
    return np.array(x), np.array(Z), np.array(i), np.array(c)


@pytest.fixture(scope="module")
def histories():
    """Items that end at a censoring time, but for two that end on a
    failure."""
    x, Z, i, c = simulate("ari", 0.5, [0.7, -0.3], 25, 11)
    last = np.flatnonzero(np.r_[i[1:] != i[:-1], True])
    several = [k for k in last if np.sum(i == i[k]) > 3][:2]
    keep = np.setdiff1d(np.arange(x.size), several)
    return x[keep], Z[keep], i[keep], c[keep]


def quiet_fit(fitter, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitter.fit(*args, **kwargs)


def life_option(fitter, dist):
    ari = fitter in (ProportionalIntensityARI, ARI)
    return {"baseline" if ari else "dist": dist}


def gaps_of(x, i):
    first = np.r_[True, i[1:] != i[:-1]]
    return np.where(first, x, x - np.r_[0.0, x[:-1]])


def ari_written_out(x, Z, i, c, theta, baseline, m):
    """The ARI log-likelihood with the reduced intensity integrated over
    each gap by quadrature."""
    k = len(baseline.parameter_names)
    rho, base, beta = theta[0], theta[1 : 1 + k], theta[1 + k :]

    def rate(t):
        return float(baseline.iif(np.array([t], dtype=float), *base)[0])

    total = 0.0
    for item in np.unique(i):
        rows = i == item
        ratio = np.exp(Z[rows][0] @ beta)
        now, past = 0.0, []
        for t, censored in zip(x[rows], c[rows]):
            R = reduction(past, rho, m)
            total -= quad(
                lambda s, R=R: ratio * (rate(s) - R), now, t, epsabs=1e-12
            )[0]
            if not censored:
                total += np.log(ratio * (rate(t) - R))
                past.append(rate(t))
            now = t
    return total


def g1_written_out(x, Z, i, c, theta):
    """The G1 log-likelihood for a Weibull life, from the hazard of each
    stretched gap."""
    q, alpha, shape, beta = theta[0], theta[1], theta[2], theta[3:]
    total = 0.0
    for item in np.unique(i):
        rows = i == item
        ratio = np.exp(Z[rows][0] @ beta)
        gaps = np.diff(np.r_[0.0, x[rows]])
        for j, (gap, censored) in enumerate(zip(gaps, c[rows])):
            scale = alpha * (1 + q) ** j
            total -= ratio * (gap / scale) ** shape
            if not censored:
                hazard = shape / scale * (gap / scale) ** (shape - 1)
                total += np.log(ratio * hazard)
    return total


# -- the likelihoods --------------------------------------------------------


@pytest.mark.parametrize("baseline, base", BASELINES)
@pytest.mark.parametrize("m", [1, 3, np.inf])
def test_ari_likelihood_is_the_one_written_out(histories, baseline, base, m):
    x, Z, i, c = histories
    data = handle_xicn(x, i, c, Z=Z)
    neg_ll = ProportionalIntensityARI.create_negll_func(
        data, baseline, np.asarray(data.Z), m=m
    )
    for rho, beta in ((0.3, [0.2, 0.5]), (0.85, [-0.4, 0.0])):
        theta = np.r_[rho, base, beta]
        expected = ari_written_out(x, Z, i, c, theta, baseline, m)
        assert -neg_ll(theta) == pytest.approx(expected, rel=1e-8)


def test_g1_likelihood_is_the_one_written_out(histories):
    x, Z, i, c = histories
    model = quiet_fit(ProportionalIntensityG1Renewal, x, Z, i, c)
    for theta in (
        model.params,
        np.array([0.3, 8.0, 1.5, 0.2, 0.5]),
        np.array([-0.4, 14.0, 2.6, -0.4, 0.0]),
    ):
        expected = g1_written_out(x, Z, i, c, theta)
        assert -model._neg_ll(theta) == pytest.approx(expected, rel=1e-10)


def check_gradient(neg_ll, theta):
    value, grad = neg_ll.value_and_grad(theta)
    assert value == pytest.approx(neg_ll(theta), rel=1e-12)
    central = []
    for k, at in enumerate(theta):
        step = 1e-6 * max(1.0, abs(at)) if abs(at) > 0.05 else 1e-7
        e = np.zeros(theta.size)
        e[k] = step
        central.append((neg_ll(theta + e) - neg_ll(theta - e)) / (2 * step))
    np.testing.assert_allclose(grad, central, rtol=1e-4, atol=1e-4)
    # ... and autograd's, which the polish of a fit uses
    from autograd import grad as traced

    np.testing.assert_allclose(grad, traced(neg_ll)(theta), rtol=1e-9)


@pytest.mark.parametrize("baseline, base", BASELINES)
@pytest.mark.parametrize("m", [1, 3, np.inf])
def test_ari_gradient_is_the_finite_difference(histories, baseline, base, m):
    x, Z, i, c = histories
    data = handle_xicn(x, i, c, Z=Z)
    neg_ll = ProportionalIntensityARI.create_negll_func(
        data, baseline, np.asarray(data.Z), m=m
    )
    check_gradient(neg_ll, np.r_[0.35, base, 0.4, -0.2])


@pytest.mark.parametrize(
    "dist, life",
    [(Weibull, [9.0, 1.8]), (LogNormal, [2.0, 0.6]), (Gamma, [2.0, 0.25])],
    ids=lambda v: getattr(v, "name", ""),
)
def test_g1_gradient_is_the_finite_difference(histories, dist, life):
    x, Z, i, c = histories
    data = handle_xicn(x, i, c, Z=Z)
    neg_ll = ProportionalIntensityG1Renewal.create_negll_func(
        data, dist, np.asarray(data.Z)
    )
    check_gradient(neg_ll, np.r_[-0.15, life, 0.4, -0.2])


# -- where the factor goes, in ARI ------------------------------------------


@pytest.mark.parametrize("m", [1, 2, np.inf])
def test_the_factor_on_the_baseline_or_on_the_whole_intensity(histories, m):
    """Multiplying each item's baseline by its factor, and reducing that
    by its own past intensities, is multiplying the reduced intensity: the
    likelihood is the sum of the plain ARI's of each item alone, on its
    own multiplied baseline."""
    x, Z, i, c = histories
    data = handle_xicn(x, i, c, Z=Z)
    neg_ll = ProportionalIntensityARI.create_negll_func(
        data, CrowAMSAA, np.asarray(data.Z), m=m
    )
    rho, alpha, shape, beta = 0.6, 9.0, 1.7, np.array([0.5, -0.8])
    total = 0.0
    for item in np.unique(i):
        rows = i == item
        own = alpha * np.exp(-(Z[rows][0] @ beta) / shape)
        alone = ARI.create_negll_func(
            handle_xicn(x[rows], None, c[rows]), CrowAMSAA, m
        )
        total += alone(np.array([rho, own, shape]))
    assert neg_ll(np.r_[rho, alpha, shape, beta]) == pytest.approx(
        total, rel=1e-12
    )


# -- the intensity's sign ---------------------------------------------------


def test_an_intensity_that_reaches_0_stays_there():
    """A falling baseline: the repairs can take all of it off after an
    item's last failure, and the item then fails no more. At a failure
    that leaves no likelihood."""
    x, i, c = np.array([4.0, 9.0, 100.0]), None, np.array([0, 0, 1])
    Z = np.full((3, 1), 0.3)
    data = handle_xicn(x, i, c, Z=Z)
    neg_ll = ProportionalIntensityARI.create_negll_func(
        data, CrowAMSAA, Z, m=1
    )
    alpha, shape = 5.0, 0.5
    rate = CrowAMSAA.iif(x, alpha, shape)
    assert rate[1] > 0.5 * rate[0] and rate[2] < 0.5 * rate[1]

    def grown(a, b, R):
        return (b / alpha) ** shape - (a / alpha) ** shape - R * (b - a)

    for rho in (0.5, 0.25):
        beta = 0.7
        ratio = np.exp(0.3 * beta)
        # The rate falls as 1 / sqrt(t): to a share rho of that at 9 at
        # 9 / rho**2, which is before 100 for the first rho alone
        end = min(9.0 / rho**2, 100.0)
        assert (end < 100.0) == (rho == 0.5)
        ll = np.log(ratio * rate[0]) - ratio * grown(0.0, 4.0, 0.0)
        ll += np.log(ratio * (rate[1] - rho * rate[0]))
        ll -= ratio * grown(4.0, 9.0, rho * rate[0])
        ll -= ratio * grown(9.0, end, rho * rate[1])
        theta = np.array([rho, alpha, shape, beta])
        assert -neg_ll(theta) == pytest.approx(ll, rel=1e-9)
        check_gradient(neg_ll, theta)
        # The second derivatives see that end move
        from autograd import hessian

        steps = 1e-5 * np.eye(4)
        by_hand = [
            (neg_ll.value_and_grad(theta + e)[1])
            - neg_ll.value_and_grad(theta - e)[1]
            for e in steps
        ]
        np.testing.assert_allclose(
            hessian(neg_ll)(theta), np.array(by_hand) / 2e-5, rtol=1e-4
        )
    assert neg_ll(np.array([0.9, alpha, shape, 0.0])) == np.inf


@pytest.mark.parametrize("m", [1, 3, np.inf])
def test_a_rising_baseline_has_a_likelihood_at_maximal_repair(histories, m):
    x, Z, i, c = histories
    # (a censoring time at the item's last failure, too)
    k = np.flatnonzero(c == 1)[0]
    x = x.copy()
    x[k] = x[k - 1]
    data = handle_xicn(x, i, c, Z=Z)
    neg_ll = ProportionalIntensityARI.create_negll_func(
        data, CrowAMSAA, np.asarray(data.Z), m=m
    )
    assert np.isfinite(neg_ll(np.array([1.0, 9.0, 1.8, 0.3, 0.1])))


def test_a_falling_baseline_is_fitted():
    """Failures that thin out with time, with long quiet ends: every start
    but the one next to minimal repair may be outside the support."""
    rng = np.random.default_rng(5)
    x, i, c, Z = [], [], [], []
    for item in range(12):
        z = item % 2
        energy = np.cumsum(rng.exponential(size=60)) / np.exp(0.6 * z)
        times = 0.05 * energy ** (1 / 0.4)
        times = times[times < 1000.0]
        x += [*times, 1000.0]
        i += [item] * (times.size + 1)
        c += [0] * times.size + [1]
        Z += [z] * (times.size + 1)
    x, i, c, Z = map(np.array, (x, i, c, Z))
    model = quiet_fit(ProportionalIntensityARI, x, Z, i, c)
    minimal = ProportionalIntensityNHPP.fit(x, Z, i, c, baseline=CrowAMSAA)
    assert model.log_likelihood >= minimal.log_likelihood - 1e-6
    assert model.model.params[1] < 1


# -- what they reduce to ----------------------------------------------------


@pytest.mark.parametrize(
    "baseline", [CrowAMSAA, Duane, CoxLewis, HPP], ids=lambda b: b.name
)
def test_ari_without_a_covariate_effect_is_the_plain_fit(histories, baseline):
    x, Z, i, c = histories
    base = quiet_fit(ARI, x, i, c, m=2, baseline=baseline)
    with pytest.warns(UserWarning, match="cannot be estimated"):
        model = ProportionalIntensityARI.fit(
            x, 0 * Z, i, c, m=2, baseline=baseline
        )
    k = base.params.size
    # (rho is on its edge for two of the baselines)
    np.testing.assert_allclose(
        model.params[:k], base.params, rtol=1e-4, atol=1e-6
    )
    assert model.log_likelihood == pytest.approx(base.log_likelihood, abs=1e-7)
    assert np.isnan(model.coeffs).all()


@pytest.mark.parametrize(
    "dist", [Weibull, LogNormal, Exponential], ids=lambda d: d.name
)
def test_g1_without_a_covariate_effect_is_the_plain_fit(histories, dist):
    x, Z, i, c = histories
    base = quiet_fit(GeneralizedOneRenewal, x, i, c, dist=dist)
    with pytest.warns(UserWarning, match="cannot be estimated"):
        model = ProportionalIntensityG1Renewal.fit(x, 0 * Z, i, c, dist=dist)
    k = base.params.size
    np.testing.assert_allclose(model.params[:k], base.params, rtol=1e-4)
    assert model.log_likelihood == pytest.approx(base.log_likelihood, abs=1e-7)


@pytest.mark.parametrize("fitter, options", ARIS)
@pytest.mark.parametrize("baseline", [CrowAMSAA, CoxLewis], ids=str)
def test_ari_minimal_repair_is_the_proportional_intensity_process(
    histories, fitter, options, baseline
):
    x, Z, i, c = histories
    model = quiet_fit(fitter, x, Z, i, c, baseline=baseline, **options)
    pi = ProportionalIntensityNHPP.fit(x, Z, i, c, baseline=baseline)
    minimal = model.repair_test().minimal
    assert minimal.log_likelihood == pytest.approx(pi.log_likelihood, abs=1e-6)
    np.testing.assert_allclose(minimal.params[3:], pi.coeffs, rtol=1e-3)


def test_ari_minimal_repair_of_a_constant_baseline(histories):
    x, Z, i, c = histories
    model = quiet_fit(ProportionalIntensityARI, x, Z, i, c, baseline=HPP)
    pi = ProportionalIntensityHPP.fit(x, Z, i, c)
    minimal = quietly(model.repair_test).minimal
    assert minimal.log_likelihood == pytest.approx(pi.log_likelihood, abs=1e-6)
    np.testing.assert_allclose(minimal.params[2:], pi.coeffs, rtol=1e-3)


def quietly(call):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call()


def test_g1_perfect_repair_is_proportional_hazards_of_the_gaps(histories):
    x, Z, i, c = histories
    model = quiet_fit(ProportionalIntensityG1Renewal, x, Z, i, c)
    ph = WeibullPH.fit(gaps_of(x, i), Z, c)
    perfect = model.repair_test().perfect
    assert perfect.log_likelihood == pytest.approx(-ph.neg_ll(), abs=1e-6)
    np.testing.assert_allclose(perfect.params[1:], ph.params, rtol=1e-3)
    assert model.repair_test().minimal is None


@pytest.mark.parametrize("m", [1, 2, np.inf])
def test_ari_and_ara_are_one_model_on_a_linear_intensity(histories, m):
    """A baseline intensity proportional to the time is proportional to
    the virtual age too, so taking a share of it off is taking the share
    of the age off: the two likelihoods are one at a shape of 2."""
    x, Z, i, c = histories
    data = handle_xicn(x, i, c, Z=Z)
    z = np.asarray(data.Z)
    ari = ProportionalIntensityARI.create_negll_func(data, CrowAMSAA, z, m=m)
    ara = ProportionalIntensityARA.create_negll_func(data, Weibull, z, m=m)
    for rho in (0.0, 0.2, 0.7, 1.0):
        theta = np.array([rho, 8.0, 2.0, 0.4, -0.6])
        assert ari(theta) == pytest.approx(ara(theta), rel=1e-11)


def test_ari_maximal_repair_of_a_linear_intensity_is_a_renewal(histories):
    """... and all of it off is as good as new: the proportional hazards
    regression of the gaps on a Rayleigh life, whose hazard is linear."""
    x, Z, i, c = histories
    data = handle_xicn(x, i, c, Z=Z)
    neg_ll = ProportionalIntensityARI.create_negll_func(
        data, CrowAMSAA, np.asarray(data.Z), m=1
    )
    ph = PH(Rayleigh).fit(gaps_of(x, i), Z, c)
    sigma, *beta = ph.params
    at = np.r_[1.0, sigma * np.sqrt(2), 2.0, beta]
    assert neg_ll(at) == pytest.approx(ph.neg_ll(), rel=1e-10)


# -- recovery ---------------------------------------------------------------


@pytest.mark.parametrize(
    "which, restoration, fitter, options, seed",
    [
        ("ari", 0.4, ProportionalIntensityARI, {"m": 1}, 2024),
        ("ari", 0.4, ProportionalIntensityARI, {"m": np.inf}, 2025),
        ("g1", -0.15, ProportionalIntensityG1Renewal, {}, 2026),
        ("g1", 0.2, ProportionalIntensityG1Renewal, {}, 2027),
    ],
    ids=["ari1", "ari_inf", "g1_worse", "g1_better"],
)
def test_recovers_the_parameters_simulated_from(
    which, restoration, fitter, options, seed
):
    x, Z, i, c = simulate(
        which, restoration, [0.7, -0.3], 300, seed, m=options.get("m", 1)
    )
    model = fitter.fit(x, Z, i, c, **options)
    # (G1 with a Weibull life has a proof: ``test_renewal_no_maximum``)
    proven = which == "g1"
    assert model.maximum == ("verified" if proven else "not proven")
    truth = np.array([restoration, 10.0, 2.0, 0.7, -0.3])
    z = (model.params - truth) / model.standard_errors()
    assert np.all(np.abs(z) < 4)
    assert np.all(model.standard_errors()[3:] < 0.08)


# -- the covariates ---------------------------------------------------------


@pytest.mark.parametrize(
    "fitter, life",
    [
        (ProportionalIntensityARI, CrowAMSAA),
        (ProportionalIntensityARI, Duane),
        (ProportionalIntensityARI, CoxLewis),
        (ProportionalIntensityG1Renewal, Weibull),
    ],
    ids=["CrowAMSAA", "Duane", "CoxLewis", "g1"],
)
def test_the_covariates_origin_moves_only_the_baseline(
    histories, fitter, life
):
    x, Z, i, c = histories
    options = life_option(fitter, life)
    near = quiet_fit(fitter, x, Z, i, c, **options)
    shift = np.array([20.0, -5.0])
    far = quiet_fit(fitter, x, Z + shift, i, c, **options)
    assert far.log_likelihood == pytest.approx(near.log_likelihood, abs=1e-6)
    np.testing.assert_allclose(far.coeffs, near.coeffs, rtol=1e-4)
    # (rho is on its edge, 0, for the log-linear baseline)
    assert far.restoration == pytest.approx(
        near.restoration, rel=1e-4, abs=1e-6
    )
    # The baseline at the new origin, seen at an item's own covariates
    for z in ([0.5, 0.5], [-1.0, 0.3]):
        z = np.array(z)
        np.testing.assert_allclose(
            far._at(z + shift).model.params,
            near._at(z).model.params,
            rtol=1e-3,
        )
    np.testing.assert_allclose(
        far.standard_errors()[3:], near.standard_errors()[3:], rtol=2e-2
    )


@pytest.mark.parametrize("fitter, options", BOTH)
def test_collinear_and_constant_columns_are_aliased(
    histories, fitter, options
):
    x, Z, i, c = histories
    wide = np.column_stack([Z[:, 0], np.ones(len(x)), Z[:, 1], Z.sum(axis=1)])
    kept = quiet_fit(fitter, x, Z, i, c, **options)
    with pytest.warns(UserWarning):
        model = fitter.fit(x, wide, i, c, **options)
    assert model.aliased.tolist() == [1, 3]
    np.testing.assert_allclose(model.coeffs[[0, 2]], kept.coeffs, rtol=1e-4)
    assert model.log_likelihood == pytest.approx(kept.log_likelihood, abs=1e-7)


@pytest.mark.parametrize("fitter, options", BOTH)
def test_covariates_that_change_within_an_item_are_refused(
    histories, fitter, options
):
    x, Z, i, c = histories
    moving = Z.copy()
    moving[np.flatnonzero(i == 3)[0], 1] += 1.0
    with pytest.raises(ValueError, match="Item 3 .*change.*fit_tvc"):
        fitter.fit(x, moving, i, c, **options)
    missing = Z.copy()
    missing[0, 0] = np.nan
    with pytest.raises(ValueError):
        fitter.fit(x, missing, i, c, **options)


@pytest.mark.parametrize("fitter, options", BOTH)
def test_a_group_without_events_has_no_finite_coefficient(
    histories, fitter, options
):
    x, Z, i, c = histories
    group = np.r_[np.zeros(len(x)), 1.0, 1.0]
    x = np.r_[x, 30.0, 30.0]
    i = np.r_[i, 98, 99]
    c = np.r_[c, 1, 1]
    with pytest.raises(NoFiniteMaximumError, match="coef_0.*Merge the group"):
        fitter.fit(x, group, i, c, **options)
    with fit_anyway(), pytest.warns(UserWarning, match="No finite maximum"):
        model = fitter.fit(x, group, i, c, **options)
    assert model.maximum == "no finite maximum"


# -- the data ---------------------------------------------------------------


@pytest.mark.parametrize("fitter, options", BOTH)
def test_fit_from_df_names_the_coefficients(histories, fitter, options):
    x, Z, i, c = histories
    df = pd.DataFrame(
        {"t": x, "id": i, "c": c, "load": Z[:, 0], "temp": Z[:, 1]}
    )
    model = fitter.fit_from_df(
        df,
        x_col="t",
        Z_cols=["load", "temp"],
        i_col="id",
        c_col="c",
        **options,
    )
    base = quiet_fit(fitter, x, Z, i, c, **options)
    np.testing.assert_allclose(model.params, base.params, rtol=1e-9)
    assert model.parameter_names[3:] == ["load", "temp"]


@pytest.mark.parametrize("fitter, options", BOTH)
def test_delayed_entry_is_as_new_at_entry(histories, fitter, options):
    x, Z, i, c = histories
    entry = np.where(i % 2 == 0, 7.0, 0.0)
    base = quiet_fit(fitter, x, Z, i, c, **options)
    late = quiet_fit(fitter, x + entry, Z, i, c, tl=entry, **options)
    np.testing.assert_allclose(late.params, base.params, rtol=1e-6)


@pytest.mark.parametrize("fitter, options", BOTH)
def test_data_and_starts_that_are_refused(histories, fitter, options):
    x, Z, i, c = histories
    left = c.copy()
    left[0] = -1
    with pytest.raises(ValueError, match="right.censored"):
        fitter.fit(x, Z, i, left, **options)
    with pytest.raises(ValueError, match="init"):
        fitter.fit(x, Z, i, c, init=[0.5, 10.0, 2.0], **options)
    base = quiet_fit(fitter, x, Z + 3, i, c, **options)
    again = quiet_fit(fitter, x, Z + 3, i, c, init=base.params, **options)
    np.testing.assert_allclose(again.params, base.params, rtol=1e-4)


def test_baselines_that_are_refused(histories):
    x, Z, i, c = histories
    with pytest.raises(ValueError, match="intensity model"):
        ProportionalIntensityARI.fit(x, Z, i, c, baseline=Weibull)
    with pytest.raises(ValueError, match="CrowAMSAA, Duane, CoxLewis or HPP"):
        ProportionalIntensityARI.fit(x, Z, i, c, baseline=GoelOkumoto)
    with pytest.raises(ValueError, match="negative values"):
        ProportionalIntensityG1Renewal.fit(x, Z, i, c, dist=Normal)
    with pytest.raises(ValueError, match="lifetime distribution"):
        ProportionalIntensityG1Renewal.fit(x, Z, i, c, dist=CrowAMSAA)
    with pytest.raises(ValueError, match="tied"):
        ProportionalIntensityG1Renewal.fit(
            [3, 3, 9, 4, 8], [0, 0, 0, 1, 1], [1, 1, 1, 2, 2]
        )
    with pytest.raises(ValueError, match="m"):
        ProportionalIntensityARI.fit(x, Z, i, c, m=0)


# -- estimates on the edge of rho's range -----------------------------------


REGULAR = [1.0, 1.2, 0.8, 1.1, 0.9, 1.0]
CLUSTERED = [1.8, 0.05, 0.05, 1.6, 0.05, 1.0]


def edge_data(pattern):
    """Four items whose gaps follow ``pattern``."""
    x, Z, i, c = [], [], [], []
    for item, (z, scale) in enumerate(
        [(0.0, 5.0), (1.0, 3.0), (0.4, 4.6), (0.8, 3.6)]
    ):
        times = np.cumsum(scale * np.array(pattern))
        x.append(times)
        Z.append(np.full(6, z))
        i.append(np.full(6, item))
        c.append(np.array([0, 0, 0, 0, 0, 1]))
    return tuple(np.concatenate(v) for v in (x, Z, i, c))


@pytest.mark.parametrize(
    "pattern, edge", [(REGULAR, 1.0), (CLUSTERED, 0.0)], ids=["1", "0"]
)
def test_ari_estimates_on_the_edge(pattern, edge):
    """Regular gaps: the most repair there is. Failures soon after one
    another, which a repair of any worth makes less likely: none."""
    x, Z, i, c = edge_data(pattern)
    model = quiet_fit(ProportionalIntensityARI, x, Z, i, c)
    assert model.rho == pytest.approx(edge, abs=1e-6)
    cov = model.covariance()
    assert np.isnan(cov[0]).all() and np.isnan(cov[:, 0]).all()
    assert np.all(np.diag(cov)[1:] > 0)
    if edge == 0:
        pi = ProportionalIntensityNHPP.fit(x, Z, i, c, baseline=CrowAMSAA)
        np.testing.assert_allclose(model.params[1:3], pi.params, rtol=1e-3)
        np.testing.assert_allclose(cov[1:, 1:], pi.covariance(), rtol=2e-2)
    assert np.isnan(model.summary()["se"].iloc[0])
    low, high = model.param_cb("rho", method="lr")
    assert (high if edge else low) == pytest.approx(edge, abs=1e-6)
    assert 0 <= low < high <= 1
    assert "edge of its range" in repr(model)
    test = model.repair_test()
    assert (test.perfect if edge else test.minimal).p_value == 1.0


# -- bounds -----------------------------------------------------------------


@pytest.mark.parametrize("fitter, options", BOTH)
def test_lr_bounds_are_where_the_profile_falls(histories, fitter, options):
    from scipy.stats import chi2

    x, Z, i, c = histories
    model = quiet_fit(fitter, x, Z, i, c, **options)
    drop = chi2.ppf(0.95, 1) / 2
    at = model.params
    low = -1.0 if fitter is ProportionalIntensityG1Renewal else 0.0
    high = np.inf if fitter is ProportionalIntensityG1Renewal else 1.0
    for end in model.param_cb("coef_0", method="lr"):

        def held(p, end=end):
            theta = np.r_[p[0], np.exp(p[1:3]), end, p[3]]
            if not low <= theta[0] <= high:
                return 1e10
            value = model._neg_ll(theta)
            return value if np.isfinite(value) else 1e10

        res = minimize(
            held,
            np.r_[at[0], np.log(at[1:3]), at[4]],
            method="Nelder-Mead",
            options={"xatol": 1e-8, "fatol": 1e-9, "maxiter": 5000},
        )
        assert model.log_likelihood + res.fun == pytest.approx(drop, abs=2e-3)


@pytest.mark.parametrize("fitter, options", BOTH)
def test_every_bound_of_a_coefficient_agrees_roughly(
    histories, fitter, options
):
    x, Z, i, c = histories
    model = quiet_fit(fitter, x, Z, i, c, **options)
    wald = model.param_cb("coef_0")
    for method in ("lr", "bootstrap", "parametric_bootstrap"):
        kw = {} if method == "lr" else {"n_boot": 60, "random_state": 1}
        cb = quietly(
            lambda m=method, k=kw: model.param_cb("coef_0", method=m, **k)
        )
        assert cb[0] < model.coeffs[0] < cb[1]
        assert 0.4 < (cb[1] - cb[0]) / (wald[1] - wald[0]) < 2.5


# -- prediction and simulation ----------------------------------------------


@pytest.mark.parametrize(
    "fitter, life, restoration, options",
    [
        (ProportionalIntensityARI, CrowAMSAA, 0.5, {"m": 2}),
        (ProportionalIntensityARI, Duane, 0.5, {"m": 1}),
        (ProportionalIntensityARI, CoxLewis, 0.5, {"m": np.inf}),
        (ProportionalIntensityG1Renewal, Weibull, -0.2, {}),
        # (a LogNormal's hazard times a constant is not a LogNormal's)
        (ProportionalIntensityG1Renewal, LogNormal, 0.3, {}),
    ],
    ids=["ari_power", "ari_duane", "ari_loglinear", "g1", "g1_lognormal"],
)
def test_simulated_gaps_have_the_models_cumulative_hazard(
    fitter, life, restoration, options
):
    from scipy.stats import kstest

    params = {
        "Crow-AMSAA": [10.0, 2.0],
        "Duane": [1.6, 0.03],
        "Cox-Lewis": [-3.0, 0.05],
        "Weibull": [10.0, 2.0],
        "LogNormal": [2.0, 0.5],
    }[life.name]
    model = fitter.from_params(
        params,
        [0.8, -0.4],
        restoration,
        **life_option(fitter, life),
        **options,
    )
    z = np.array([1.0, 0.5])
    data = model.count_terminated_simulation_data(
        5, z, items=200, random_state=3
    )
    x = np.asarray(data.x)
    prepared = handle_xicn(
        x,
        np.asarray(data.i),
        np.asarray(data.c),
        Z=np.broadcast_to(z, (x.size, 2)),
        as_recurrent_data=True,
    )
    residuals = fitter._rescaled_increments(model, prepared)
    assert residuals.mean() == pytest.approx(1.0, abs=0.1)
    assert kstest(residuals, "expon").pvalue > 1e-3


def test_ari_mcf_matches_the_poisson_process_at_minimal_repair():
    model = ProportionalIntensityARI.from_params([10.0, 2.0], [0.7], 0.0)
    t = np.array([5.0, 10.0, 20.0])
    expected = np.exp(0.7 * 0.5) * (t / 10.0) ** 2
    got = model.mcf(t, [0.5], items=4000, random_state=7)
    assert np.all(np.abs(got - expected) < 5 * np.sqrt(expected / 4000))


def test_what_a_g1_coefficient_does_to_the_expected_failures():
    """The docstring's reading: with a Weibull baseline the covariate
    multiplies every gap by exp(-coefficient / shape), so on common random
    numbers the MCF is the baseline item's on a stretched time axis."""
    model = ProportionalIntensityG1Renewal.from_params([10.0, 2.0], [0.7], 0.1)
    t = np.array([5.0, 12.0, 25.0, 40.0])
    np.testing.assert_allclose(
        model.mcf(t, [1.0], items=300, random_state=2),
        model.mcf(t * np.exp(0.7 / 2.0), [0.0], items=300, random_state=2),
        rtol=1e-12,
    )


def test_ari_next_failure_uses_the_units_covariates(histories):
    x, Z, i, c = histories
    model = quiet_fit(ProportionalIntensityARI, x, Z, i, c, m=2)
    alpha, shape = model.model.params
    expected, rates = [], []
    for item in np.unique(i):
        rows = i == item
        failures = x[rows & (c == 0)]
        now = x[rows][-1]
        ratio = np.exp(Z[rows][0] @ model.coeffs)
        past = list(shape / alpha * (failures / alpha) ** (shape - 1))
        R = reduction(past, model.rho, 2)
        grown = ((now + 4) / alpha) ** shape - (now / alpha) ** shape
        expected.append(np.exp(-ratio * (grown - 4 * R)))
        end = shape / alpha * ((now + 4) / alpha) ** (shape - 1)
        rates.append(ratio * (end - R))
    np.testing.assert_allclose(model.next_failure_sf(4.0), expected)
    np.testing.assert_allclose(model.next_failure_hf(4.0), rates)
    median = model.next_failure_qf(0.5)
    np.testing.assert_allclose(
        np.diag(model.next_failure_sf(median)), 0.5, rtol=1e-8
    )


@pytest.mark.parametrize("dist", [Weibull, LogNormal], ids=lambda d: d.name)
def test_g1_next_failure_uses_the_units_covariates(histories, dist):
    x, Z, i, c = histories
    model = quiet_fit(ProportionalIntensityG1Renewal, x, Z, i, c, dist=dist)
    expected = []
    for item in np.unique(i):
        rows = i == item
        failures = x[rows & (c == 0)]
        since = x[rows][-1] - (failures[-1] if failures.size else 0.0)
        ratio = np.exp(Z[rows][0] @ model.coeffs)
        scale = (1 + model.q) ** failures.size
        ends = np.array([since + 4, since]) / scale
        H = model.model.Hf(ends)
        expected.append(np.exp(-ratio * (H[0] - H[1])))
    np.testing.assert_allclose(model.next_failure_sf(4.0), expected, rtol=1e-9)
    draws = model.next_failure_random(
        4000, states=model.states([0.0], Z=[[1.0, 0.0]]), random_state=1
    )
    chance = model.next_failure_sf(
        5.0, states=model.states([0.0], Z=[[1.0, 0.0]])
    )
    assert np.mean(draws > 5.0) == pytest.approx(chance[0], abs=0.04)
    # ... and the forecast's own simulation of the next failures
    out = surpyval.forecast(
        model,
        age=[0.0],
        horizon=5.0,
        Z=[[1.0, 0.0]],
        items=4000,
        random_state=1,
    )
    assert out.probability[0, 0] == pytest.approx(1 - chance[0], abs=1e-9)


# -- the model --------------------------------------------------------------


@pytest.mark.parametrize("fitter, options", BOTH)
def test_serialises(histories, fitter, options):
    x, Z, i, c = histories
    model = quiet_fit(fitter, x, Z, i, c, unit="hours", **options)
    again = surpyval.from_dict(json.loads(json.dumps(model.to_dict())))
    assert isinstance(again, RenewalRegressionModel)
    assert again.kind == model.kind
    np.testing.assert_array_equal(again.params, model.params)
    np.testing.assert_allclose(again.covariance(), model.covariance())
    np.testing.assert_array_equal(
        again.mcf([5, 20], [1, 0], items=50, random_state=0),
        model.mcf([5, 20], [1, 0], items=50, random_state=0),
    )
    pickled = pickle.loads(pickle.dumps(model))
    assert pickled.log_likelihood == model.log_likelihood
    with pytest.raises(ValueError):
        again.param_cb("coef_1", method="lr")


@pytest.mark.parametrize("fitter, options", BOTH)
def test_with_params_and_from_params(histories, fitter, options):
    x, Z, i, c = histories
    model = quiet_fit(fitter, x, Z, i, c, **options)
    other = model.with_params([0.5, 9.0, 2.0, 0.1, 0.2])
    assert other.kind == model.kind
    np.testing.assert_array_equal(other.params, [0.5, 9.0, 2.0, 0.1, 0.2])
    with pytest.raises(ValueError):
        model.with_params([-1.5, 9.0, 2.0, 0.1, 0.2])
    with pytest.raises(ValueError, match="coeffs"):
        fitter.from_params([10.0, 2.0], [], 0.5)
    with pytest.raises(ValueError):
        fitter.from_params([10.0, 2.0], [0.7], -1.5)


@pytest.mark.parametrize("fitter, options", BOTH)
def test_diagnostics(histories, fitter, options):
    x, Z, i, c = histories
    model = quiet_fit(fitter, x, Z, i, c, **options)
    # A maximum over the baseline's scale: the cumulative hazard over
    # every gap, censored ones too, sums to the events
    data = model._neg_ll.args[0]
    increments = fitter._rescaled_increments(model, data)
    assert increments.sum() == pytest.approx((c == 0).sum(), rel=1e-4)
    np.testing.assert_allclose(model.residuals(), increments[c == 0])
    report = model.diagnose(n_boot=20, random_state=1)
    assert "fit" in str(report)
    assert model.plot(items=20, random_state=1) is not None


def test_ari_minimal_repair_advice_names_the_regression():
    x, Z, i, c = edge_data(CLUSTERED)
    model = quiet_fit(ProportionalIntensityARI, x, Z, i, c)
    said = str(quietly(lambda: model.diagnose(n_boot=20, random_state=1)))
    said = " ".join(said.split())
    assert "ProportionalIntensityNHPP.fit" in said
