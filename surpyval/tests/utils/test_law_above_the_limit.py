"""``law_above_the_limit``: its log-likelihoods beside numbers of 600 digits,
and that a law is only found where there is one. Seeds fixed before the first
run."""

import numpy as np
import pytest

from surpyval.utils import law_above_the_limit as laws
from surpyval.utils.windowed_maximum_proof import Seen

mp = pytest.importorskip("mpmath")

INF = np.inf


def _rows(rng, ended):
    """Six units, each with a predictor of its own."""
    s = rng.random(6)
    entry = np.where(rng.random(6) < 0.7, s * rng.random(6), -INF)
    kind = np.zeros(6, int) if ended else rng.integers(0, 3, 6)
    e = np.where(kind == 1, s + 0.5 * rng.random(6), INF)
    e = np.where(kind == 0, s, e)
    end, eta = np.full(6, INF), rng.normal(size=6) * rng.choice([0.1, 1, 3])
    if ended:
        end = np.where(rng.random(6) < 0.7, s + rng.random(6), INF)
        entry = np.where(np.isinf(end) & np.isinf(entry), 0.0, entry)
        eta = np.where(np.isinf(end), np.abs(eta), eta)
        eta = np.where(np.isinf(entry), -np.abs(eta), eta)
    return Seen(s, e, entry, end, np.eye(6), np.ones(6), 1e-10, 0.0), eta


def _term(seen, i, eta, b, link):
    """What unit ``i`` adds, by the definition."""
    s, e, low, high = (
        mp.mpf(float(v[i])) for v in (seen.s, seen.e, seen.l, seen.r)
    )
    eta, b = mp.mpf(float(eta)), mp.mpf(float(b))
    root = mp.sqrt(b)

    def left(y):
        if y == -mp.inf:
            return mp.mpf(1)
        if y == mp.inf:
            return mp.mpf(0)
        if link == "cloglog":
            return mp.exp(-mp.exp(eta + b * y) / b)
        return mp.erfc((eta / root + root * y) / mp.sqrt(2)) / 2

    if link == "cloglog":
        density = mp.exp(eta + b * s) * left(s)
    else:
        density = root * mp.npdf(eta / root + root * s)
    chance = density if s == e else left(s) - left(e)
    return mp.log(chance / (left(low) - left(high)))


@pytest.mark.parametrize(
    "adds, link, ended",
    [
        (laws._rising, "cloglog", False),
        (laws._gathered, "probit", False),
        (laws._in_windows, "probit", True),
    ],
)
def test_the_log_likelihood_beside_many_digits(adds, link, ended):
    compared = 0
    with mp.workdps(600), np.errstate(all="ignore"):
        for seed in range(25):
            rng = np.random.default_rng([31, seed])
            seen, eta = _rows(rng, ended)
            b = 4.0 ** -rng.integers(0, 3)
            terms, size = adds(seen, eta, b)
            for i in np.flatnonzero(np.isfinite(terms)):
                exact = _term(seen, i, eta[i], b, link)
                assert abs(terms[i] - float(exact)) <= 1e-12 * size[i]
                compared += 1
    assert compared > 100


@pytest.mark.parametrize("wide", [1e-3, 1e-5, 1e-7])
def test_a_failure_known_to_a_short_range(wide):
    """Its hazard is far below what it was the difference of."""
    s = np.array([0.1, 0.4, 0.7, 0.9])
    entry, never = 0.5 * s, np.full(4, INF)
    seen = Seen(s, s + wide, entry, never, np.eye(4), np.ones(4), 1e-10, 0.0)
    eta = np.array([0.5, 1.0, 2.0, 4.0])
    for adds, link in ((laws._rising, "cloglog"), (laws._gathered, "probit")):
        for b in 4.0 ** -np.arange(5):
            with mp.workdps(600), np.errstate(all="ignore"):
                terms, size = adds(seen, eta, b)
                for i in range(4):
                    exact = _term(seen, i, eta[i], b, link)
                    assert abs(terms[i] - float(exact)) <= 1e-12 * size[i]


@pytest.mark.parametrize("link", ["cloglog", "probit"])
@pytest.mark.parametrize(
    "s, found", [([0.8, 0.9], True), ([0.01, 0.02, 0.03, 0.9], False)]
)
def test_a_law_is_found_only_where_one_is_above(link, s, found):
    """Failures late in the time watched, and most of them early."""
    s = np.array(s)
    n = s.size
    seen = Seen(
        s, s, 0 * s, np.full(n, INF), np.ones((n, 1)), np.ones(n), 1e-10, 0.0
    )
    rate = n / s.sum()
    k = np.array([np.log(rate) if link == "cloglog" else rate])
    assert laws.law_above(seen, link, k, n * np.log(rate) - n) is found


@pytest.mark.parametrize("s, found", [([0.4, 0.6], True), ([0, 1], False)])
def test_a_law_in_windows_that_end(s, found):
    """Two failures in one window: about its middle, or at its two ends."""
    s, one = np.clip(s, 0.02, 0.98), np.ones(2)
    seen = Seen(s, s, 0 * one, one, np.ones((2, 1)), one, 1e-10, 0.0)
    # (the best flat law is as likely everywhere)
    assert laws.law_above(seen, "probit", np.zeros(1), 0.0) is found
