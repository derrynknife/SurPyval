"""The limit of the GeneralizedF as P runs to infinity, where the log of the
time is asymmetric Laplace, and the best of them on the data.

The likelihood of the limit has a corner at every failure. It was searched
from the fit alone, and on 10 of 40 samples of 10 to 30 lives, some below a
detection limit, the peak found was up to 0.75 below the highest. The
likelihood-ratio bounds are measured from the best the family comes to.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import (
    gammainc,
    gammaincc,
    gammainccinv,
    gammaincinv,
    gammaln,
)

from surpyval import GeneralizedF, SurpyvalData
from surpyval.univariate.parametric import _likelihood_ratio
from surpyval.univariate.parametric.distributions import _laplace_limit
from surpyval.univariate.parametric.distributions._cut_off_laws import (
    best_cut_off_law,
)
from surpyval.univariate.parametric.distributions._gamma_edge import GammaEdge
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


# -- the edge of a likelihood-ratio region that is on the limit ---------------

CRIT = 3.841458820694124


def _law_functions(t, p):
    """The survival at ``t`` and the quantile at ``p`` of ``(mu, a, b)``."""

    def sf(mu, a, b):
        below, _ = _member(mu, a, b)
        return 1 - below(np.log(t))

    def quantile(mu, a, b):
        share = b / (a + b)
        if p < share:
            return np.exp(mu + np.log(p / share) / a)
        return np.exp(mu - np.log((1 - p) / (1 - share)) / b)

    return sf, quantile


def _own_extreme(rows, floor, psi, side, starts):
    """The furthest that a penalised simplex search finds of ``psi`` over the
    laws no less likely than ``floor``."""
    best = -INF
    likely = _laplace_limit.laplace_log_likelihood
    for start in starts:
        for weight in (1e1, 1e3, 1e5):

            def short(u, weight=weight):
                law = u[0], *np.exp(np.clip(u[1:], -9, 9))
                missing = floor - likely(rows, *law)[0]
                if not np.isfinite(missing):
                    return 1e9
                return weight * max(missing, 0.0) - side * psi(*law)

            found = minimize(
                short,
                start,
                method="Nelder-Mead",
                options={"maxiter": 4000, "xatol": 1e-9, "fatol": 1e-11},
            )
            start = found.x
        law = start[0], *np.exp(np.clip(start[1:], -9, 9))
        if likely(rows, *law)[0] >= floor - 1e-6:
            best = max(best, side * psi(*law))
    return side * best


@pytest.mark.parametrize("seed", [0, 1, 4])
def test_the_extremes_over_the_laws_the_level_allows(seed):
    """No search from 30 places finds a law further out that is as likely, and
    each extreme is of one that is."""
    x, c = _sample(seed)
    data = SurpyvalData(x, c)
    law = _laplace_limit.best_laplace(data)
    pieces = _laplace_limit.laplace_regions(
        data, law, CRIT / 2, GeneralizedF._ridge_params
    )
    rows = _laplace_limit._rows(data)
    floor = _laplace_limit.laplace_log_likelihood(rows, *law)[0] - CRIT / 2
    y = np.log(x)
    rng = np.random.default_rng(seed)
    starts = [
        (rng.uniform(y.min(), y.max()), *rng.uniform(-0.5, 2.5, 2))
        for _ in range(30)
    ]
    for psi in _law_functions(np.quantile(x, 0.7), 0.3):
        ends = np.array([piece.extremes(psi) for piece in pieces])
        for side, end in ((-1, ends[:, 0].min()), (1, ends[:, 1].max())):
            own = _own_extreme(rows, floor, psi, side, starts)
            assert side * (own - end) < 2e-4 * abs(end)
            assert side * (end - own) < 2e-2 * abs(end)


def test_every_piece_of_the_region_is_found():
    """The likelihood has a peak at every failure, and the laws between them
    can be less likely than the level allows: on these 19 lives the last
    piece, about the failure at 83.88, has the largest survivals at 25."""
    x = [6.59] * 8 + [6.72, 8.67, 8.77, 10.14, 15.95, 18.05, 18.51]
    x += [23.52, 28.44, 40.75, 83.88]
    data = SurpyvalData(x, [-1] * 8 + [0] * 11)
    law = _laplace_limit.best_laplace(data)
    pieces = _laplace_limit.laplace_regions(
        data, law, 1.79, GeneralizedF._ridge_params
    )
    ends = sorted(piece.ends_of_mu for piece in pieces)
    assert len(ends) == 2 and ends[1][0] < np.log(83.88) < ends[1][1]
    sf, _ = _law_functions(25.0, 0.5)
    upper = [piece.extremes(sf)[1] for piece in pieces]
    assert max(upper) == max(upper[1:]) > upper[0] + 0.03
    assert all(a[1] < b[0] for a, b in zip(ends, ends[1:]))
    # Between them no law is likely enough
    whole = pieces[0]
    for (_, a), (b, _) in zip(ends, ends[1:]):
        assert whole.holds((a + b) / 2) is None


#: 25 lives, 12 of them below a detection limit
ON_TWO_SIDES = [6.89] * 12 + [6.9, 6.94, 7.99, 8.07, 8.09, 8.09, 8.3, 9.17]
ON_TWO_SIDES += [11.76, 13.9, 14.21, 16.1, 20.6]


def _gamma_survival(t, mu, sigma, Q):
    """The generalised gamma's, from its definition."""
    k = Q**-2
    u = k * np.exp(Q * (np.log(t) - mu) / sigma)
    return gammaincc(k, u) if Q > 0 else gammainc(k, u)


def _gamma_neg_ll(x, c, mu, sigma, Q):
    k, w = Q**-2, (np.log(x) - mu) / sigma
    log_f = np.log(abs(Q)) + k * np.log(k) - np.log(sigma * x) - gammaln(k)
    log_f = log_f + k * (Q * w - np.exp(Q * w))
    below = np.log1p(-_gamma_survival(x, mu, sigma, Q))
    return -np.sum(np.where(c == -1, below, log_f))


#: 14 lives, 5 of them below a detection limit
ON_A_CUT_OFF = [3.18] * 5 + [3.28, 5.11, 5.25, 6.52, 6.8, 6.83, 9.64]
ON_A_CUT_OFF += [10.12, 12.09]


@pytest.mark.parametrize(
    "lives, below, t, ends",
    [
        # The best generalised gamma has Q = -5.2, and the largest survivals
        # that the level allows are of ones at Q = 0.7: 0.2486, where the
        # searches in four parameters gave 0.2396
        (ON_TWO_SIDES, 12, 12.616, (0.03704, 0.24857)),
        # The best is cut off at the largest life, and a change of 1e-3 in
        # its mu takes it out of the region; the smallest survivals are of
        # ones at Q = 2: 0.0487, where the searches gave 0.0785
        (ON_A_CUT_OFF, 5, 9.664, (0.04867, 0.28456)),
    ],
)
def test_the_edge_at_p_of_0_is_followed_far_from_its_best_law(
    lives, below, t, ends
):
    x = np.array(lives)
    c = np.repeat([-1, 0], [below, len(x) - below])
    data = SurpyvalData(x, c)
    neg_ll = _own_likelihood(data)
    best = min(
        GeneralizedF._gg_fit(data)._neg_ll,
        GeneralizedF._ridge_limits(neg_ll, MIDDLE, data)["best"][0],
    )
    parts = GeneralizedF._lr_limit_regions(
        neg_ll, best + CRIT / 2, MIDDLE, data
    )
    assert [type(p).__name__ for p in parts][:1] == ["GammaEdge"]
    ranges = parts[0].ranges(lambda theta: float(GeneralizedF.sf(t, *theta)))
    found = min(r[0] for r in ranges), max(r[1] for r in ranges)

    def least(target):
        """The least negative log-likelihood of one with that survival."""

        def held(u):
            sigma, Q = np.exp(u[0]), u[1]
            if not 1e-3 < abs(Q) < 12 or not 1e-3 < sigma < 20:
                return 1e9
            k = Q**-2
            tail = (gammainccinv if Q > 0 else gammaincinv)(k, target)
            mu = np.log(t) - sigma * np.log(tail / k) / Q
            value = _gamma_neg_ll(x, c, mu, sigma, Q)
            return value if np.isfinite(value) else 1e9

        starts = [(s, q) for s in (-1, -0.4, 0) for q in (-5, -1, 0.7, 2)]
        with np.errstate(all="ignore"):
            return min(
                minimize(held, start, method="Nelder-Mead").fun
                for start in starts
            )

    assert found == pytest.approx(ends, abs=1e-4)
    for end in found:
        assert 2 * (least(end) - best) == pytest.approx(CRIT, abs=2e-3)


#: Lives, of which the first so many are below a detection limit, whose
#: symmetric Laplace law is inside the region of 95%
EVERY_Q = {
    8: [13.98] * 5
    + [15.15, 15.56, 17.33, 17.92, 18.18, 18.78, 19.03, 19.77, 20.36]
    + [20.83, 20.97, 21.97, 25.13, 25.27, 25.72, 25.87, 29.48, 31.1]
    + [31.29, 36.35, 39.69, 43.47],
    13: [2.85] * 4
    + [3.13, 3.24, 3.31, 3.37, 3.63, 3.77, 4.23, 4.43, 4.54, 5.01]
    + [5.23, 5.75, 5.91, 6.04, 6.66, 8.98],
    18: ON_TWO_SIDES,
    23: [4.35] * 5 + [4.74, 5.29, 5.8, 5.97, 6.7, 7.05, 8.91],
    25: [6.36] * 6
    + [7.36, 7.75, 9.12, 10.24, 12.02, 12.03, 14.55, 20.68, 22.23]
    + [24.64, 34.43],
}
#: And some whose is outside: its deviance is 4.08
NOT_EVERY_Q = [6.03] * 4 + [6.05, 7.13, 8.2, 8.42, 8.7, 8.84, 9.17, 9.9]
NOT_EVERY_Q += [13.18, 13.2, 13.53, 14.48, 15.01, 18.2, 19.0]


@pytest.mark.parametrize(
    "lives, below, every",
    [
        (EVERY_Q[8], 5, True),
        (EVERY_Q[13], 4, True),
        (EVERY_Q[18], 12, True),
        (EVERY_Q[23], 5, True),
        (EVERY_Q[25], 6, True),
        (NOT_EVERY_Q, 4, False),
    ],
)
def test_q_has_no_end_where_the_symmetric_law_is_allowed(lives, below, every):
    """An end of Q was given on the first five, such as -2.37 on the fifth,
    with no word said. On the last it has one."""
    x, c = np.array(lives), np.repeat([-1, 0], [below, len(lives) - below])
    data = SurpyvalData(x, c)
    neg_ll, y = _own_likelihood(data), np.log(x)
    limits = GeneralizedF._ridge_limits(neg_ll, MIDDLE, data)
    best = min(GeneralizedF._gg_fit(data)._neg_ll, limits["best"][0])

    def symmetric(u):
        """The Laplace law's: density a e^(-a |y - mu|) / 2 of the log."""
        off, a = np.exp(u[1]) * (y - u[0]), np.exp(u[1])
        failed = np.log(a / 2) - np.abs(off) - y
        chance = np.where(off < 0, np.exp(off) / 2, 1 - np.exp(-off) / 2)
        return -np.sum(np.where(c == -1, np.log(chance), failed))

    found = min(
        (
            minimize(symmetric, (mu, a), method="Nelder-Mead")
            for mu in np.linspace(1.2, 3.2, 11)
            for a in (0.0, 1.0)
        ),
        key=lambda res: res.fun,
    )
    assert (2 * (found.fun - best) < CRIT) == every
    ends = GeneralizedF._lr_endless(neg_ll, best + CRIT / 2, MIDDLE, data)
    assert ends == ((2,) if every else ())
    # Members at any Q come to it, with the same slope a on either side
    mu, a = found.x[0], np.exp(found.x[1])
    for Q in (-50.0, -3.0, 50.0):
        member = (mu, np.sqrt(2 / 1e14) / a, Q, 1e14)
        assert neg_ll(member) == pytest.approx(found.fun, abs=1e-3)


@pytest.mark.slow
@pytest.mark.parametrize(
    "lives, below, lower",
    [(EVERY_Q[25], 6, -INF), (NOT_EVERY_Q, 4, -0.5564)],
)
def test_the_bound_on_q_there(lives, below, lower):
    x, c = np.array(lives), np.repeat([-1, 0], [below, len(lives) - below])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = GeneralizedF.fit(x, c=c)
        ends = model.param_cb("Q", method="lr")
    assert ends == pytest.approx([lower, INF], abs=1e-3)


#: 16 lives, 6 of them below a detection limit
WIDE_ON_THE_EDGE = [0.68] * 6 + [0.72, 2.89, 4.49, 4.73, 5.87, 6.31, 7.48]
WIDE_ON_THE_EDGE += [8.93, 10.46, 10.86]


def test_the_largest_sigma_is_a_generalised_gammas():
    """The bound on sigma ended at 0.305, where the least deviance is 1.04."""
    x, c = np.array(WIDE_ON_THE_EDGE), np.repeat([-1, 0], [6, 10])
    data = SurpyvalData(x, c)
    neg_ll = _own_likelihood(data)
    gamma = GeneralizedF._gg_fit(data)
    best = min(
        gamma._neg_ll,
        GeneralizedF._ridge_limits(neg_ll, MIDDLE, data)["best"][0],
    )
    edge = GammaEdge(neg_ll, gamma.params, best + CRIT / 2)
    upper = max(r[1] for r in edge.ranges(lambda theta: float(theta[1])))
    assert upper == pytest.approx(0.89028, abs=1e-3)

    def held(u):
        value = _gamma_neg_ll(x, c, u[0], upper, u[1])
        return value if 1e-3 < abs(u[1]) < 50 and np.isfinite(value) else 1e9

    with np.errstate(all="ignore"):
        least = min(
            minimize(held, (mu, Q), method="Nelder-Mead").fun
            for mu in (1.0, 1.5, 2.0, 2.5)
            for Q in (-2.0, -0.5, 0.5, 1.0, 2.0, 5.0)
        )
    assert 2 * (least - best) == pytest.approx(CRIT, abs=5e-3)


@pytest.mark.slow
def test_the_bound_on_sigma_there():
    x, c = np.array(WIDE_ON_THE_EDGE), np.repeat([-1, 0], [6, 10])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = GeneralizedF.fit(x, c=c)
        ends = model.param_cb("sigma", method="lr")
    assert ends == pytest.approx([0.0, 0.89028], abs=1e-3)


#: Where the search for the best generalised gamma stopped on those lives, by
#: the processor. There is none: as Q grows with sigma Q held, they come to a
#: power law that is cut off at the last failure.
ON_ITS_WAY = [
    (2.385080316520291, 0.002345253137216305, 1029.0580425457547),
    (2.385080420076432, 0.002238404621933114, 1077.6850077549602),
    (2.3850, 0.03, 80.5),
]


def _edge_on_its_way(at, mirrored=False, only=None):
    """The laws at P = 0, looked for from the one ``at``, that a level of 95%
    allows on ``WIDE_ON_THE_EDGE``, or on their inverses."""
    x, c = np.array(WIDE_ON_THE_EDGE), np.repeat([-1, 0], [6, 10])
    if mirrored:
        x, c, at = 1 / x, -c, (-at[0], at[1], -at[2])
    data = SurpyvalData(x, c)
    own = _own_likelihood(data)

    def neg_ll(theta):
        return own(theta) if only is None or only(*theta[:3]) else INF

    limit = best_cut_off_law(data, logs=True)
    most = CRIT / 2 - limit.log_likelihood
    return GammaEdge(neg_ll, np.array(at), most, limit), limit, most


@pytest.mark.parametrize("mirrored", [False, True])
@pytest.mark.parametrize("at", ON_ITS_WAY)
def test_a_fit_on_its_way_to_a_power_law_has_the_whole_region(at, mirrored):
    """From the first, the upper end of the bound on sigma was 0.0042 and that
    of the one on Q 4577, where the second gave 0.8903 and none: the places
    of the region that were searched from were not known to be joined."""
    edge, limit, most = _edge_on_its_way(at, mirrored)
    # The law's own likelihood, F = (x / 10.86)^A, or one from the cut on
    x, A = np.array(WIDE_ON_THE_EDGE), limit.rate
    assert np.exp(-limit.side * limit.cut) == pytest.approx(10.86)
    own = 6 * A * np.log(0.68 / 10.86)
    own += np.sum(np.log(A) + A * np.log(x[6:] / 10.86))
    own -= np.sum(np.log(1 / x[6:] if mirrored else x[6:]))
    assert limit.log_likelihood == pytest.approx(own, abs=1e-8)

    (sigma,), (Q,) = edge.ranges_of(1), edge.ranges_of(2)
    assert sigma == pytest.approx((0.0, 0.89031), abs=1e-4)
    side = -1 if mirrored else 1
    assert sorted(side * np.array(Q)) == pytest.approx([2.7648, INF], abs=1e-3)
    assert len(edge.ranges_of(0)) == 1
    if mirrored:
        return
    # The sigmas between have a law that is allowed, by the density above
    # (which loses the lives below the limit at the smallest)
    c = np.repeat([-1, 0], [6, 10])
    for held in (0.15, 0.3, 0.6, 0.85):

        def fallen(u, held=held):
            value = _gamma_neg_ll(x, c, u[0], held, u[1])
            return value if np.isfinite(value) else 1e9

        start = limit.cut - 0.4 * held, 1 / (A * held)
        with np.errstate(all="ignore"):
            assert minimize(fallen, start, method="Nelder-Mead").fun < most


def test_pieces_that_are_apart_are_not_joined():
    """With no law at a Q from 3 to 5 the region is in two, and a bound that
    is found in the one below is not taken out to the other."""
    edge, *_ = _edge_on_its_way(
        ON_ITS_WAY[0], only=lambda mu, sigma, Q: not 3 < Q < 5
    )
    assert len(edge.ranges_of(2)) == 1  # (the search from Q = 8 on)
    edge.places.insert(7, edge._best_at(2.9, np.array([1.9, np.log(0.85)])))
    edge._last, edge._pieces, edge._sizes = edge._last + 1, None, {}
    low, high = sorted(edge.ranges_of(2))
    assert low[0] == pytest.approx(2.7648, abs=1e-2)
    assert 2.9 <= low[1] <= 3.0 and 5.0 <= high[0] <= 8.0 and high[1] == INF
    joined = _likelihood_ratio._joined
    assert joined(2.85, 1, [low, high]) == low[1]
    assert joined(9.0, 1, [low, high]) == INF


def test_a_law_more_likely_than_the_best_is_not_in_the_region():
    """The searches went to a sigma of 1e-152, where the density had lost its
    digits, and the lower bound of the survival at 5.18 was 2.2e-308."""
    x = np.array(ON_A_CUT_OFF)
    data = SurpyvalData(x, np.repeat([-1, 0], [5, 9]))
    neg_ll = _own_likelihood(data)
    gamma = GeneralizedF._gg_fit(data)
    lost = np.array([-19.35, np.log(1.03e-152), -2933.6])
    edge = GammaEdge(neg_ll, gamma.params, gamma._neg_ll + CRIT / 2)
    assert edge._room(lost) < 0

    # Whatever a likelihood says out there
    def says_too_much(theta):
        return -3060.0 if theta[1] < 1e-100 else neg_ll(theta)

    edge = GammaEdge(says_too_much, gamma.params, gamma._neg_ll + CRIT / 2)
    assert edge._room(lost) < 0 < edge._room(edge.at)


def test_a_bound_is_taken_out_to_what_it_joins():
    joined = _likelihood_ratio._joined
    # Further out, not as far, and from the other side
    assert joined(0.5, 1, [(0.2, 0.6), (0.3, 0.4)]) == 0.6
    assert joined(0.5, 0, [(0.2, 0.6), (0.3, 0.4)]) == 0.2
    # One range joins the next, whatever their order; one apart does not
    assert joined(0.5, 1, [(0.65, 0.8), (0.4, 0.7), (0.9, 1.0)]) == 0.8
    # Within the searches' own precision the bound stays as it is
    assert joined(0.5, 1, [(0.2, 0.50002)]) == 0.5
    # And no bound is made of none
    assert np.isnan(joined(np.nan, 1, [(0.2, 0.6)]))
    assert joined(INF, 1, [(0.2, 0.6)]) == INF
    # A range without an end takes it there
    assert joined(0.5, 1, [(0.2, INF)]) == INF
    assert joined(0.5, 0, [(-INF, 0.6)]) == -INF
    assert joined(0.5, 1, [(0.6, INF)]) == 0.5
