"""A GeneralizedGamma fit to failures at known ages proven to be the
maximum: the ceiling of ``_generalized_gamma_maximum.gap`` over every
parameter value, through the fitter's family hook ``_ceiling_above_fit``.
Seeds were fixed before the first run."""

import pickle
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric import (
    _generalized_gamma_maximum as maximum,
)
from surpyval.univariate.parametric._generalized_gamma_maximum import (
    _fit_value,
    decide,
    gap,
)
from surpyval.univariate.parametric.fitters import mle
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import estimates_only, quiet_maximum_warnings

GG = sp.GeneralizedGamma

#: Seven failures at Unix times, a relative 3e-9 apart (the second reading)
UNIX = 1.7e9 + np.array(
    [-3.4478149, -1.0881751, -0.8762527, -0.3748446]
    + [0.3465552, 0.7907715, 1.9357727]
)


def drawn(law, size, seed):
    rng = np.random.default_rng([20261229, size, seed])
    if law == "Weibull":
        return rng.weibull(1.5, size) * 100
    if law == "LogNormal":
        return np.exp(rng.normal(4, 0.5, size))
    return np.abs(100 + 20 * rng.normal(size=size)) + 1


def fitted(x, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return GG.fit(x, **kwargs)


def standardised(x):
    least = x.min()
    logs = np.log1p((x - least) / least)
    w = np.full(len(x), 1 / len(x))
    y = logs - np.sum(w * logs)
    return logs, w, least, float(np.sqrt(np.sum(w * y * y)))


@pytest.mark.parametrize("law", ["Weibull", "LogNormal", "Normal"])
@pytest.mark.parametrize("size", [10, 30, 100])
def test_fits_with_a_maximum_away_from_the_normal_are_verified(law, size):
    """Where ``decide`` says there is a maximum and the fit is not next to
    the Normal (``|Q|`` above 0.05, where the cells are of the first order),
    the fit is proven to be within ``PROVEN_WITHIN`` of it."""
    seen = 0
    for seed in range(6):
        x = drawn(law, size, seed)
        if decide(x).exists is not True:
            continue
        model = fitted(x)
        if abs(model.params[2]) < 0.05:
            continue
        seen += 1
        assert model.maximum == "verified"
        assert 0 <= model.maximum_gap <= PROVEN_WITHIN
    assert seen or size == 10


def test_the_value_of_a_fit_is_the_fitters():
    """On ordinary ages the value ``gap`` works from is the fitter's own
    log-likelihood, to its rounding."""
    for law in ("Weibull", "LogNormal", "Normal"):
        x = drawn(law, 50, 0)
        model = fitted(x)
        logs, w, least, spread = standardised(x)
        value, error = _fit_value(logs, w, least, spread, model.params)
        assert error < 1e-12
        L = len(x) * (value - np.log(spread) - np.mean(np.log(x)))
        assert L == pytest.approx(model.log_likelihood, abs=1e-9)


def test_ages_close_together_for_their_size_are_verified_in_silence():
    """At Unix times sigma is 8e-10, and the fitter's log-likelihood is off
    by 4.6e-6 (the rounding of log x over sigma); the value ``gap`` works
    from bounds its own rounding (2.4e-10 a unit). Nothing is warned: the
    Weibull and LogNormal fits that give the starts say nothing of it."""
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        model = GG.fit(UNIX)
    assert [str(w.message) for w in said] == []
    assert model.maximum == "verified"
    logs, w, least, spread = standardised(UNIX)
    value, error = _fit_value(logs, w, least, spread, model.params)
    assert 0 < error < 1e-9


@pytest.mark.parametrize("units", [10**4, 10**5, 10**6])
def test_the_tilted_sums_keep_their_digits_with_an_age_far_out(units):
    """As _D (the decision): one age sqrt(units) sd out and the rest
    together, D and D' against 60 digits, from the rows and by the series."""
    mp = pytest.importorskip("mpmath")
    w = np.array([units - 1.0, 1.0]) / units
    y = np.array([0.0, 1.0])
    y = y - np.sum(w * y)
    y = y / np.sqrt(np.sum(w * y * y))
    series = maximum._power_moments(y, w)
    betas = np.array([0.5, 1.0, 3.0]) / y.max()
    for given in (None, series):
        D, mean, _, _ = maximum._moments(y, w, betas, given)
        with mp.workdps(60):
            W = mp.fsum(mp.mpf(a) for a in w)
            centre = mp.fsum(mp.mpf(a) * mp.mpf(b) for a, b in zip(w, y)) / W
            for i, beta in enumerate(betas):
                e = [mp.exp(mp.mpf(beta) * (mp.mpf(b) - centre)) for b in y]
                S0 = mp.fsum(mp.mpf(a) * x for a, x in zip(w, e))
                S1 = mp.fsum(
                    mp.mpf(a) * mp.mpf(b) * x for a, b, x in zip(w, y, e)
                )
                assert abs((D[i] - mp.log(S0 / W)) / mp.log(S0 / W)) < 1e-14
                assert abs(mean[i] - S1 / S0) < 1e-14


def test_a_member_below_the_maximum_is_not_verified():
    """The LogNormal start and a member off the peak are not the maximum:
    a member above them is found, or the ceiling does not close."""
    x = drawn("Weibull", 30, 1)
    assert decide(x).exists is True
    model = fitted(x)
    mu, sigma, Q = model.params
    assert gap(x, None, (mu, sigma, Q), PROVEN_WITHIN) is not None
    for off in [(mu, sigma, 0.0), (mu + 0.01 * sigma, sigma, Q)]:
        assert gap(x, None, off, PROVEN_WITHIN) is None


def test_no_maximum_is_never_verified():
    """A fit made, all the same, where there is no maximum (quietly, as
    ``fit_best`` does) is below the limit, and no ceiling says otherwise."""
    for seed in range(40):
        x = drawn("Weibull", 10, seed)
        if decide(x).exists is False:
            break
    else:
        raise AssertionError("no sample of 10 without a maximum")
    with quiet_maximum_warnings():
        model = fitted(x)
    assert model.maximum != "verified"
    assert gap(x, None, tuple(model.params), PROVEN_WITHIN) is None


def test_not_in_refits(monkeypatch):
    """A bootstrap's or a jackknife's refits (``estimates_only``) don't
    work out the ceiling: nobody reads their label."""
    calls = []
    real = maximum.gap
    monkeypatch.setattr(
        maximum, "gap", lambda *a, **k: calls.append(1) or real(*a, **k)
    )
    x = drawn("Weibull", 30, 2)
    fitted(x)
    assert calls
    calls.clear()
    with estimates_only():
        fitted(x)
    assert not calls


@pytest.mark.parametrize(
    "kwargs",
    [
        {"c": [0] * 29 + [1]},
        {"fixed": {"Q": 1.0}},
        {"tl": 0.1},
    ],
)
def test_only_failures_at_known_ages_with_every_parameter_free(
    kwargs, monkeypatch
):
    calls = []
    real = maximum.gap
    monkeypatch.setattr(
        maximum, "gap", lambda *a, **k: calls.append(1) or real(*a, **k)
    )
    x = drawn("Weibull", 30, 2)
    fitted(x, **kwargs)
    assert not calls


def test_running_out_of_work_is_kept_for_one_fit_only(monkeypatch):
    """Next to the Normal the cells are of the first order, and a ceiling
    that doesn't close stops at ``_WORK`` points times rows. The fit's other
    starts don't try it again on a fit no higher (``memo``), and the next
    fit knows nothing of it: the memo is the fit's own (``one_fit``)."""
    x = drawn("LogNormal", 30, 3)
    assert decide(x).exists is True
    params = tuple(fitted(x).params)
    assert gap(x, None, params, PROVEN_WITHIN, memo={}) is not None
    memo: dict = {}
    monkeypatch.setattr(maximum, "_WORK", 200.0)
    assert gap(x, None, params, PROVEN_WITHIN, memo=memo) is None
    assert len(memo) == 1
    monkeypatch.setattr(maximum, "_WORK", 2e7)
    assert gap(x, None, params, PROVEN_WITHIN, memo=memo) is None
    # (a fit higher than the one that ran out is tried again)
    memo = {key: target - 1e-3 for key, target in memo.items()}
    assert gap(x, None, params, PROVEN_WITHIN, memo=memo) is not None
    assert mle._ONE_FIT.get() is None
    monkeypatch.setattr(maximum, "_WORK", 200.0)
    assert fitted(x).maximum != "verified"
    monkeypatch.setattr(maximum, "_WORK", 2e7)
    assert fitted(x).maximum == "verified"
    assert mle._ONE_FIT.get() is None


@pytest.mark.parametrize(
    "law, seed", [("Weibull", 2), ("LogNormal", 3), ("Normal", 0)]
)
def test_the_label_does_not_depend_on_the_order_of_the_starts(law, seed):
    """From the default start, the Weibull's, the LogNormal's and the
    answer itself (a start the user gives is searched first)."""
    x = drawn(law, 30, seed)
    model = fitted(x)
    mu, sigma, Q = model.params
    for init in ([mu, sigma, 0.0], [mu, sigma, 1.0], [mu, sigma, Q]):
        assert fitted(x, init=init).maximum == model.maximum


def test_counts_and_repeated_rows_get_the_same_label():
    rng = np.random.default_rng([20261229, 7])
    x = np.round(rng.weibull(1.5, 25) * 100, 1)
    n = rng.integers(1, 5, 25)
    by_count, repeated = fitted(x, n=n), fitted(np.repeat(x, n))
    assert by_count.maximum == repeated.maximum == "verified"
    assert by_count.params == pytest.approx(repeated.params, rel=1e-6)


def test_nothing_of_the_proof_is_kept_on_the_model():
    model = fitted(drawn("Weibull", 30, 2))
    assert model.maximum == "verified"
    again = pickle.loads(pickle.dumps(model))
    assert again.maximum == "verified"
    assert again.maximum_gap == model.maximum_gap
    assert not [k for k in vars(model) if "memo" in k or "one_fit" in k]


def test_fits_in_threads_keep_their_own_memo():
    """Two fits at once, in two threads: each its own label. A thread starts
    from an empty context, so no interleaving of the two can change it: the
    test does not depend on timing."""
    samples = [drawn("Weibull", 30, 2), drawn("Normal", 30, 0)]
    alone = [fitted(x).maximum for x in samples]
    with ThreadPoolExecutor(2) as pool:
        both = list(pool.map(lambda x: fitted(x).maximum, samples * 2))
    assert both == alone * 2


def test_a_proven_fit_still_says_whether_q_is_nearly_level(monkeypatch):
    """The warning that the data hardly fix Q is of any maximum: a proven
    one is asked too (it sat in ``_warn_if_below_a_limit``, which a proven
    answer skips)."""
    asked = []
    monkeypatch.setattr(
        type(GG), "_warn_if_nearly_level", lambda self, r: asked.append(r)
    )
    model = fitted(drawn("Weibull", 30, 2))
    assert model.maximum == "verified"
    assert len(asked) == 1
