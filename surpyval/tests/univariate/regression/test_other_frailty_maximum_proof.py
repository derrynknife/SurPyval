"""The proof on request that a lognormal or inverse Gaussian frailty fit is
the maximum (``frailty/_other_variance_proof.py``), and whether there is one
(``frailty/_on_request.py``), against likelihoods integrated by scipy. The
seeds were fixed before the results were seen."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize

from surpyval import CoxFrailty, Exponential, Weibull, WeibullFrailty
from surpyval.univariate.regression.frailty import _other_variance_proof as op
from surpyval.univariate.regression.frailty._on_request import (
    has_maximum,
    prove,
)
from surpyval.univariate.regression.frailty.frailty_fitter import (
    FrailtyFitter,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError

from .test_frailty_maximum_proof import sample

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def fit(seed, family, part=1):
    fitter, x, Z, c, g = sample(seed, part)
    dist = Weibull if fitter is WeibullFrailty else Exponential
    model = FrailtyFitter.create(dist, family).fit(x, Z=Z, c=c, groups=g)
    return model, x, Z, c, g


def log_density(v, theta, family):
    if family == "lognormal":
        return -0.5 * v**2 / theta - 0.5 * np.log(2 * np.pi * theta)
    return (
        -0.5 * np.log(2 * np.pi * theta) - 0.5 * v - (np.cosh(v) - 1) / theta
    )


def integral(D, H, theta, family):
    """One group's integral over the log-frailty, by ``quad``."""

    def logs(v):
        return D * v - H * np.exp(v) + log_density(v, theta, family)

    v = np.linspace(-40 * np.sqrt(theta) - 5, 12, 40001)
    values = logs(v)
    peak, top = v[values.argmax()], values.max()
    near = v[values > top - 60]
    ends = near.min() - 1e-3, near.max() + 1e-3
    out = 0.0
    for low, high in ((ends[0], peak), (peak, ends[1])):
        out += quad(
            lambda s: np.exp(logs(s) - top),
            low,
            high,
            epsabs=0,
            epsrel=1e-12,
            limit=400,
        )[0]
    return top + np.log(out)


@pytest.mark.parametrize("family", op.FAMILIES)
@pytest.mark.parametrize("theta", [1e-4, 0.03, 1.0, 25.0, 900.0])
def test_the_integrals_and_their_means(family, theta):
    D = np.array([0.0, 0, 1, 2, 7, 60])
    H = np.array([1e-3, 4.0, 0.5, 3.0, 9.0, 40.0])
    nu = 1 / theta
    scaled = family == "inverse_gaussian"
    groups = op._Family(family, D).groups(H * nu if scaled else H, nu)
    per = nu if scaled else 1.0
    for j, power in enumerate((0, 1, 2)):
        want = [integral(d + power, h, theta, family) for d, h in zip(D, H)]
        if power == 0:
            base = np.array(want)
            # (the failures' hazards give back D ln nu)
            got = groups[0] + (D * np.log(nu) if scaled else 0.0)
            np.testing.assert_allclose(got, base, atol=2e-10)
        else:
            mean = np.exp(np.array(want) - base) / per**power
            np.testing.assert_allclose(groups[j], mean, rtol=2e-9)


def log_likelihood(model, params, theta):
    data = model._fit_data
    k = len(model.dist_params)
    x, c, inv = data["x"], data["c"], data["inv"]
    eta = np.exp(data["Z"] @ params[k:])
    H = np.bincount(inv, weights=eta * model.dist.Hf(x, *params[:k]))
    D = np.bincount(inv, weights=(c == 0))
    dead = c == 0
    out = np.sum(np.log(eta * model.dist.hf(x, *params[:k]))[dead])
    return out + sum(integral(d, h, theta, model.family) for d, h in zip(D, H))


@pytest.mark.parametrize("family", op.FAMILIES)
@pytest.mark.parametrize("seed", [600, 601, 602, 603])
def test_nothing_is_higher_than_a_proven_fit(seed, family):
    """At a few variances about the fit's and far from it, the other
    parameters at their best."""
    model, *_ = fit(seed, family)
    found = prove(model)
    assert found.better is None
    if found.gap is None:
        assert "rule for the integral" in found.reason
        return
    assert 0 < found.gap <= PROVEN_WITHIN
    k = len(model.dist_params)
    start = np.r_[np.log(model.dist_params), model.beta]

    def f(v, theta):
        params = np.r_[np.exp(v[:k]), v[k:]]
        with np.errstate(all="ignore"):
            out = -log_likelihood(model, params, theta)
        return out if np.isfinite(out) else 1e30

    around = max(model.theta, 0.05)
    for theta in (0.4 * around, 1.1 * around, 8 * around):
        res = minimize(
            f,
            start,
            args=(theta,),
            method="Nelder-Mead",
            options={"maxfev": 60},
        )
        assert -res.fun <= -model._neg_ll + found.gap + 1e-7


@pytest.mark.parametrize("family", op.FAMILIES)
def test_most_fits_are_proven(family):
    proven = []
    for seed in range(600, 625):
        try:
            model, *_ = fit(seed, family)
        except NoFiniteMaximumError:
            continue
        found = prove(model)
        assert found.better is None or found.better[2] < 0.01
        # (the fit's own rule for a lognormal's integral is off by more than
        # the proof allows where the variance is large)
        if family == "inverse_gaussian" or model.theta < 2:
            proven.append(found.gap is not None)
    assert np.mean(proven) >= 0.9


def test_a_lognormal_with_a_higher_peak_without_a_frailty():
    """The search stopped at a variance of 2.61, 0.053 lower."""
    model, *_ = fit(76, "lognormal", part=21)
    assert model.theta == 0
    np.testing.assert_allclose(model._neg_ll, 11.6924154, atol=1e-6)
    assert prove(model).gap <= PROVEN_WITHIN


def test_a_fit_off_the_maximum_is_not_proven():
    model, *_ = fit(601, "inverse_gaussian")
    assert prove(model).gap is not None
    model.dist_params = model.dist_params * 1.02
    assert prove(model).gap is None


# -- is there a maximum? ------------------------------------------------------


@pytest.mark.parametrize(
    "family", ["gamma", "lognormal", "inverse_gaussian", "positive_stable"]
)
def test_there_is_a_maximum(family):
    model, *_ = fit(601, family)
    exists, why = has_maximum(model)
    assert exists is True and why


def test_what_is_not_known_or_not_so():
    x, n, g = [3.0, 5, 7, 11, 20], [2, 2, 1, 3, 2], [0, 1, 2, 3, 4]
    rng = np.random.default_rng(1)
    # One failure to a group: the limit is a Pareto law, and nothing is said
    alone = WeibullFrailty.fit(rng.weibull(2, 30), groups=np.arange(30))
    assert has_maximum(alone)[0] is None
    from surpyval.utils.no_maximum import fit_anyway

    with fit_anyway():
        tied = WeibullFrailty.fit(x, n=n, groups=g)
    assert has_maximum(tied)[0] is False
    late = WeibullFrailty.fit(
        rng.weibull(2, 30) + 0.5, groups=np.repeat(np.arange(10), 3), tl=0.4
    )
    assert has_maximum(late)[0] is None and prove(late).gap is None
    cox = CoxFrailty.fit(
        rng.weibull(2, 30), groups=np.repeat(np.arange(10), 3)
    )
    assert has_maximum(cox)[0] is True and prove(cox).gap is not None
