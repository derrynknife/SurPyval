"""The limit of the GeneralizedF as P runs to infinity, where the log of the
time is asymmetric Laplace, and the best of them on the data.

The likelihood of the limit has a corner at every failure. It was searched
from the fit alone, and on 10 of 40 samples of 10 to 30 lives, some below a
detection limit, the peak found was up to 0.75 below the highest. The
likelihood-ratio bounds are measured from the best the family comes to.
"""

import numpy as np
import pytest
from scipy.optimize import minimize

from surpyval import GeneralizedF, SurpyvalData
from surpyval.univariate.parametric.distributions import _laplace_limit
from surpyval.univariate.parametric.fitters._truncated_maximum import Rows

INF = np.inf


def _member(mu, a, b):
    """The failure and the survival function and the density, on the log of
    the time, of the law about ``mu``."""

    def below(y):
        if y <= mu:
            return b / (a + b) * np.exp(a * (y - mu))
        return 1 - a / (a + b) * np.exp(-b * (y - mu))

    def density(y):
        return (
            a * b / (a + b) * np.exp(a * (y - mu) if y < mu else b * (mu - y))
        )

    return below, density


def test_the_likelihood_of_every_kind_of_row():
    table = [
        # start, end, tl, tr, units, exact
        (1.0, 1.0, -INF, INF, 2, True),
        (1.0, 1.0, 0.5, 2.0, 1, True),
        (-INF, 0.8, -INF, INF, 1, False),
        (-INF, 0.8, -INF, 1.5, 1, False),
        (0.4, INF, -INF, INF, 3, False),
        (0.9, INF, 0.1, INF, 1, False),
        (0.4, 1.6, -INF, INF, 1, False),
        (0.4, 0.6, 0.1, 1.9, 2, False),
        (1.2, 1.9, 0.1, 1.9, 1, False),
    ]
    *ends, n, exact = (np.array(v) for v in zip(*table))
    rows = Rows(*ends, n.astype(float), exact)
    laws = [(0.2, 3.0, 0.7), (1.0, 1.0, 1.0), (0.7, 2.0, 5.0), (2.5, 0.4, 2)]
    got = _laplace_limit.laplace_log_likelihood(rows, *np.transpose(laws))
    for value, law in zip(got, laws):
        below, density = _member(*law)
        total = 0.0
        for start, end, tl, tr, k, is_exact in table:
            top = density(end) if is_exact else below(end) - below(start)
            total += k * np.log(top / (below(tr) - below(tl)))
        assert value == pytest.approx(total, rel=1e-12)
    # Far from every row, and cut off at its place, it is still a number
    far = _laplace_limit.laplace_log_likelihood(rows, 0.95, 1e8, 1e-8)
    assert far[0] == -INF or np.isfinite(far[0])


def _sample(seed):
    """10 to 30 lives, those up to a detection limit known only to be."""
    rng = np.random.default_rng([20261225, 32, seed])
    n, sigma = int(rng.integers(10, 31)), rng.uniform(0.3, 0.9)
    x = np.exp(2 + sigma * rng.logistic(size=n) / 1.8).round(2) + 0.01
    limit = float(np.quantile(x, rng.uniform(0.15, 0.5)).round(2))
    below = x <= limit
    return np.where(below, limit, x), np.where(below, -1, 0)


def _by_looking_everywhere(x, c):
    """The best law's log-likelihood on the log of the time, with the place
    at each of 400 and at every row, from closed forms written here."""
    y = np.log(x)
    left, seen = y[c == -1], y[c == 0]

    def fallen(logs, mu):
        a, b = np.exp(np.clip(logs, -12, 18))
        above = a / (a + b) * np.exp(-b * np.maximum(left - mu, 0.0))
        under = np.log(b / (a + b)) + a * np.minimum(left - mu, 0.0)
        below = np.where(left < mu, under, np.log1p(-above))
        d = seen - mu
        exact = np.log(a * b / (a + b)) + np.where(d < 0, a * d, -b * d)
        return -(below.sum() + exact.sum())

    places = np.concatenate([np.linspace(y.min() - 1, y.max() + 1, 400), y])
    rates = [(i, j) for i in (-1, 1, 3) for j in (-1, 1, 3)]
    first = [min(rates, key=lambda r, m=m: fallen(r, m)) for m in places]
    values = [fallen(r, m) for r, m in zip(first, places)]
    best = INF
    for k in np.argsort(values)[:60]:
        found = minimize(
            fallen, first[k], args=(places[k],), method="Nelder-Mead"
        )
        best = min(best, found.fun)
    return -best


@pytest.mark.parametrize("seed", range(12))
def test_the_best_of_them_is_found(seed):
    x, c = _sample(seed)
    data = SurpyvalData(x, c)
    law = _laplace_limit.best_laplace(data)
    rows = _laplace_limit._rows(data)
    found = _laplace_limit.laplace_log_likelihood(rows, *law)[0]
    assert found >= _by_looking_everywhere(x, c) - 1e-6
    even = _laplace_limit.best_laplace(data, symmetric=True)
    assert even[1] == even[2]
    assert _laplace_limit.laplace_log_likelihood(rows, *even)[0] <= found


def _own_likelihood(data):
    def neg_ll(params):
        return GeneralizedF._neg_ll_func(data, *params, 0.0, 0.0, 1.0)

    return neg_ll


#: A member in the middle of the samples, to search from as from a fit
MIDDLE = [2.0, 0.5, 0.3, 1.0]


def test_a_member_of_the_family_is_as_likely_as_the_limit():
    """So it is the family's own likelihood that comes to it, whatever the
    closed form says; and the best limit is no worse than the peak next to
    the fit, and on some samples better."""
    better = 0
    for seed in range(12):
        x, c = _sample(seed)
        data = SurpyvalData(x, c)
        neg_ll = _own_likelihood(data)
        law = _laplace_limit.best_laplace(data)
        rows = _laplace_limit._rows(data)
        own = _laplace_limit.laplace_log_likelihood(rows, *law)[0]
        own -= np.log(x[c == 0]).sum()
        near = GeneralizedF._ridge_limits(neg_ll, MIDDLE)["best"][0]
        limit = GeneralizedF._ridge_limits(neg_ll, MIDDLE, data)
        if max(law[1:]) < 1e6:
            # (else it is cut off at its place, and members come to it later)
            member = GeneralizedF._ridge_params(*law, 1e-9)
            assert neg_ll(member) == pytest.approx(-own, abs=1e-5)
            assert limit["best"][0] <= -own + 1e-5
        assert limit["best"][0] <= near
        assert min(limit["Q_sides"]) == limit["best"][0]
        assert limit["best"][0] <= limit["symmetric"][0]
        better += limit["best"][0] < near - 1e-3
    assert better >= 2


def test_another_likelihood_than_the_datas_own_keeps_to_the_fit():
    x, c = _sample(0)
    data = SurpyvalData(x, c)

    def neg_ll(params):
        return GeneralizedF._neg_ll_func(data, *params, 0.0, 0.0, 1.5)

    plain = GeneralizedF._ridge_limits(neg_ll, MIDDLE)
    assert GeneralizedF._ridge_limits(neg_ll, MIDDLE, data) == plain
