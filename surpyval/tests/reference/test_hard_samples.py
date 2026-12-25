"""Ten samples that are hard to fit, each with the best answer known.

A fit that stops at a lower peak passes every check made at that peak: its
gradient is 0 and its Hessian positive definite. Only a sample whose best
answer is known shows it. The set is fixed. Each fit should reach the best
answer's log-likelihood to ``STANDARD``; one that falls short is a strict
expected failure with today's shortfall, so a cure has to take the mark
away.

What is called the best answer rests on nothing of SurPyval's:

- the likelihoods are written out below from the families' definitions and
  evaluated at 30 digits, and each answer is a peak of its own;
- for each sample, 40 searches from random starts on a second copy of
  those likelihoods, in double precision, found nothing higher (25 December
  2026).

``data/hard_samples.json`` holds the samples, the answers (in the order of
the model's parameters, an offset first) and their negative
log-likelihoods. The answer to ``bs_lower_peak`` is a limit that no member of
the family reaches.
"""

import json
import warnings
from pathlib import Path

import mpmath as mp
import numpy as np
import pytest

import surpyval as sp
from surpyval.utils.surpyval_data import SurpyvalData

#: The most log-likelihood a fit may be short of the best answer.
STANDARD = 1e-6

_FILE = Path(__file__).parent / "data" / "hard_samples.json"
SAMPLES = json.loads(_FILE.read_text())

#: Today's shortfall and what the fit says of itself, and whether the fit
#: takes more than 5 s.
SHORT = {
    "two_peaks": (
        "5.03 short, called verified: stops at the lower of two peaks. A "
        "covariate near 200 puts the scale at Z = 0 at 3.5e34",
        False,
    ),
    "po_lognormal": (
        "0.93 short, called verified: a lower peak, of several, on ten rows "
        "truncated on both sides",
        False,
    ),
    "gamma_offset": (
        "0.38 short, called verified: a lower peak, with the offset at the "
        "other end of a long ridge",
        False,
    ),
    "bs_lower_peak": (
        "0.10 short, called verified: a finite peak, lower than the limit "
        "as alpha grows without end",
        False,
    ),
    "ig_ph": (
        "31.5 short, called no finite maximum: the search follows a "
        "coefficient off to a limit, away from the peak",
        True,
    ),
    "gf_left": (
        "11.1 short, called no finite maximum: the search runs to a limit "
        "of the family, away from the peak",
        True,
    ),
    "ig_po": (
        "9.87 short, called no finite maximum: the search runs to a limit, "
        "away from the peak",
        True,
    ),
    "ph_expoweibull": (
        "0.05 short on the machine it was last measured on and 1.91 on "
        "another, called no finite maximum: the search runs along a ridge "
        "to a limit, away from the peak",
        True,
    ),
    "gompertz_rt": (
        "0.49 short, called no finite maximum: the search runs to a limit "
        "of the truncated law, away from the peak",
        False,
    ),
    "gamma_narrow": (
        "0.06 short, called unverified: at a shape of 2.8e7 the search "
        "stops before the peak",
        True,
    ),
}


# -- the likelihoods, from the definitions ------------------------------------
#
# Each family gives (F, S, f) at a time.


def _Phi(z):
    return mp.erfc(-z / mp.sqrt(2)) / 2


def _phi(z):
    return mp.exp(-z * z / 2) / mp.sqrt(2 * mp.pi)


def _weibull(x, alpha, beta):
    H = (x / alpha) ** beta
    return -mp.expm1(-H), mp.exp(-H), beta / x * H * mp.exp(-H)


def _lognormal(x, mu, sigma):
    z = (mp.log(x) - mu) / sigma
    return _Phi(z), _Phi(-z), _phi(z) / (sigma * x)


def _gamma(x, alpha, beta):
    def f(y):
        return mp.exp(
            alpha * mp.log(beta)
            + (alpha - 1) * mp.log(y)
            - beta * y
            - mp.loggamma(alpha)
        )

    sd = mp.sqrt(alpha) / beta
    if alpha > 1e4:
        # The series for the incomplete gamma function does not converge
        # there: the density summed over 40 standard deviations below x
        steps = (40, 20, 12, 8, 5, 3, 2, 1, 0)
        F = mp.quad(f, [x - k * sd for k in steps])
        return F, 1 - F, f(x)
    F = mp.gammainc(alpha, 0, beta * x, regularized=True)
    S = mp.gammainc(alpha, beta * x, mp.inf, regularized=True)
    return F, S, f(x)


def _birnbaum_saunders(x, alpha, beta):
    up, down = mp.sqrt(x / beta), mp.sqrt(beta / x)
    z = (up - down) / alpha
    return _Phi(z), _Phi(-z), _phi(z) * (up + down) / (2 * alpha * x)


def _birnbaum_saunders_limit(x, c):
    """As ``alpha`` grows with ``c = alpha sqrt(beta)`` held."""
    z = mp.sqrt(x) / c
    return _Phi(z), _Phi(-z), _phi(z) / (2 * c * mp.sqrt(x))


def _inverse_gaussian(x, mu, lam):
    q = mp.sqrt(lam / x)
    u, v = q * (x / mu - 1), q * (x / mu + 1)
    tail = mp.exp(2 * lam / mu) * _Phi(-v)
    f = mp.sqrt(lam / (2 * mp.pi * x**3)) * mp.exp(-u * u / 2)
    return _Phi(u) + tail, _Phi(-u) - tail, f


def _expo_weibull(x, alpha, beta, mu):
    H = (x / alpha) ** beta
    G = -mp.expm1(-H)
    f = mu * beta / x * H * mp.exp(-H) * G ** (mu - 1)
    return G**mu, -mp.expm1(mu * mp.log(G)), f


def _gompertz(x, shape, rate):
    H = rate / shape * mp.expm1(shape * x)
    return -mp.expm1(-H), mp.exp(-H), rate * mp.exp(shape * x - H)


def _generalized_f(x, mu, sigma, Q, P):
    """Prentice's (1975) parametrisation, as R's flexsurv has it."""
    delta = mp.sqrt(Q * Q + 2 * P)
    s1 = 2 / (Q * Q + 2 * P + Q * delta)
    s2 = 2 / (Q * Q + 2 * P - Q * delta)
    odds = s1 / s2 * mp.exp((mp.log(x) - mu) * delta / sigma)
    B = odds / (1 + odds)
    F = mp.betainc(s1, s2, 0, B, regularized=True)
    S = mp.betainc(s2, s1, 0, 1 - B, regularized=True)
    f = delta / (sigma * x) * B**s1 * (1 - B) ** s2 / mp.beta(s1, s2)
    return F, S, f


FAMILIES = {
    "Weibull": _weibull,
    "LogNormal": _lognormal,
    "Gamma": _gamma,
    "BirnbaumSaunders": _birnbaum_saunders,
    "BirnbaumSaundersLimit": _birnbaum_saunders_limit,
    "InverseGaussian": _inverse_gaussian,
    "ExpoWeibull": _expo_weibull,
    "Gompertz": _gompertz,
    "GeneralizedF": _generalized_f,
}


def _with_covariates(kind, base, k):
    """``base``'s ``(F, S, f)`` where ``k = exp(beta'Z)`` multiplies the
    hazard (``"PH"``) or the odds of survival (``"PO"``)."""
    F, S, f = base
    if kind == "PH":
        return 1 - S**k, S**k, k * f * S ** (k - 1)
    if kind == "PO":
        D = F + k * S
        return F / D, k * S / D, k * f / D**2
    return base


def _neg_ll(sample, params, family=None):
    """The negative log-likelihood of ``sample`` at ``params``, at 30
    digits: each row its density, or the chance of its side, over that of
    its truncation window."""
    data, kind = sample["data"], sample["kind"]
    x = data["x"]
    Z = data.get("Z", [[]] * len(x))
    law = FAMILIES[family or sample["family"]]
    params = [mp.mpf(p) for p in params]
    gamma = params.pop(0) if data.get("offset") else mp.mpf(0)
    q = len(Z[0])
    theta, beta = params[: len(params) - q], params[len(params) - q :]

    def rows(key, default):
        value = data.get(key, default)
        return value if isinstance(value, list) else [value] * len(x)

    def at(time, k):
        base = law(mp.mpf(repr(time)) - gamma, *theta)
        return _with_covariates(kind, base, k)

    total = mp.mpf(0)
    for xi, zi, c, n, tl, tr in zip(
        x, Z, rows("c", 0), rows("n", 1), rows("tl", None), rows("tr", None)
    ):
        k = mp.exp(mp.fsum(b * mp.mpf(repr(z)) for b, z in zip(beta, zi)))
        F, S, f = at(xi, k)
        F_low = at(tl, k)[0] if tl is not None else mp.mpf(0)
        F_high = at(tr, k)[0] if tr is not None else mp.mpf(1)
        row = {0: f, 1: S, -1: F}[c]
        total -= n * (mp.log(row) - mp.log(F_high - F_low))
    return total


@pytest.fixture(autouse=True)
def _thirty_digits():
    with mp.workdps(30):
        yield


# -- the best answers ---------------------------------------------------------


@pytest.mark.parametrize("name", SAMPLES)
def test_the_best_answer_known_is_a_peak(name):
    """The value recorded is the likelihood's at the answer recorded, and
    it is lower a little way off in each parameter."""
    sample = SAMPLES[name]
    family = "BirnbaumSaundersLimit" if name == "bs_lower_peak" else None
    best = sample["best"]
    value = _neg_ll(sample, best, family)
    assert abs(value - mp.mpf(sample["neg_ll"])) < 1e-9
    for j in range(len(best)):
        for step in (-1e-3, 1e-3):
            off = [mp.mpf(p) for p in best]
            off[j] *= 1 + step
            assert _neg_ll(sample, off, family) > value + 1e-8, (j, step)


def test_the_limit_is_approached_and_not_reached():
    """``bs_lower_peak``: along ``beta = (c / alpha)^2`` the likelihood
    rises to the limit's, by a factor of 100 nearer for 10 times alpha."""
    sample = SAMPLES["bs_lower_peak"]
    c, slope = sample["best"]
    short = [
        _neg_ll(sample, [alpha, (mp.mpf(c) / alpha) ** 2, slope])
        - mp.mpf(sample["neg_ll"])
        for alpha in (30, 300, 3000)
    ]
    assert short[0] > short[1] > short[2] > 0
    assert mp.almosteq(short[1] / short[2], 100, rel_eps=0.01)


def _model(sample):
    dist = getattr(sp, sample["family"])
    return getattr(sp, sample["kind"])(dist) if sample["kind"] else dist


def _arrays(sample):
    return {
        key: np.array(value) if isinstance(value, list) else value
        for key, value in sample["data"].items()
    }


@pytest.mark.parametrize("name", SAMPLES)
def test_surpyvals_likelihood_is_right_at_the_best_answer(name):
    """So a fit that falls short does so by its search, and not by its
    likelihood."""
    sample = SAMPLES[name]
    model, data = _model(sample), _arrays(sample)
    params = list(sample["best"])
    expected = sample["neg_ll"]
    if name == "bs_lower_peak":
        params = [300.0, (params[0] / 300.0) ** 2, params[1]]
        expected = float(_neg_ll(sample, params))
    if sample["kind"]:
        value = model.neg_ll(SurpyvalData(**data), *params)
    else:
        offset = data.pop("offset", False)
        gamma = params.pop(0) if offset else 0.0
        for key in ("x", "tl", "tr"):
            if key in data:
                data[key] = data[key] - gamma
        value = model._neg_ll_func(
            SurpyvalData(**data), *params, 0.0, 0.0, 1.0
        )
    np.testing.assert_allclose(float(value), expected, rtol=0, atol=1e-7)


# -- the fits -----------------------------------------------------------------


def _marked(name):
    reason, slow = SHORT[name]
    marks = [
        pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason)
    ]
    return pytest.param(name, marks=marks + [pytest.mark.slow] * slow)


@pytest.mark.parametrize("name", [_marked(name) for name in SAMPLES])
def test_the_fit_reaches_the_best_answer_known(name):
    sample = SAMPLES[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _model(sample).fit(**_arrays(sample))
    short = model.neg_ll() - sample["neg_ll"]
    # (nor may it be higher: the best answer known would not be the best)
    assert -STANDARD <= short <= STANDARD, (short, model.maximum)
