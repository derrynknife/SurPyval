"""``method='bootstrap'`` on the summaries of a non-parametric estimate:
``quantile_cb``, ``median_cb``, ``mean_cb`` and ``rmst`` (#1637, D3).

Each is the case bootstrap's percentile interval of the summary of the
refitted estimate (Efron 1981, the bootstrap of the Kaplan-Meier median;
Efron and Tibshirani 1993, ch. 13; Davison and Hinkley 1997, sections
3.5 and 5.2.2). Checked against the ideal bootstrap, enumerated in exact
arithmetic on a tiny sample, and the edges and refusals.
"""

import itertools
import math
import warnings
from collections import Counter
from fractions import Fraction

import numpy as np
import pytest

import surpyval as sp
from surpyval import KaplanMeier

# Four units, the second censored.
X4 = [1, 2, 3, 4]
C4 = [0, 1, 0, 0]
B = 4999


def _steps(drawn):
    """The Kaplan-Meier steps (time, survival) of the units ``drawn``
    (indices into X4, with repeats), in exact arithmetic."""
    S = Fraction(1)
    out = []
    for u in sorted({X4[i] for i in drawn}):
        r = sum(1 for i in drawn if X4[i] >= u)
        d = sum(1 for i in drawn if X4[i] == u and C4[i] == 0)
        S *= Fraction(r - d, r)
        out.append((u, S))
    return out


def _quantile(drawn, p):
    """inf{t: F(t) >= p}, inf where the estimate never reaches p."""
    for u, S in _steps(drawn):
        if 1 - S >= p:
            return Fraction(u)
    return math.inf


def _area(drawn, tau):
    """The area under the estimate to ``tau``; None where ``tau`` is past
    the resample's last time with its estimate above 0 (not estimable)."""
    steps = _steps(drawn)
    if tau > steps[-1][0] and steps[-1][1] > 0:
        return None
    area, previous, S = Fraction(0), Fraction(0), Fraction(1)
    for u, S_u in steps:
        if u >= tau:
            break
        area += (u - previous) * S
        previous, S = Fraction(u), S_u
    return area + (tau - previous) * S


def _ideal(statistic):
    """The ideal bootstrap distribution of ``statistic`` over all 4^4
    ordered resamples, each equally likely (Efron and Tibshirani 1993,
    section 6.2), among those that define it: (value, probability)."""
    G = Counter()
    for drawn in itertools.product(range(4), repeat=4):
        value = statistic(drawn)
        if value is not None:
            G[value] += 1
    total = sum(G.values())
    return sorted((v, Fraction(k, total)) for v, k in G.items())


def _ideal_quantile(dist, p):
    """The ``p`` quantile of ``dist`` and its distance from the CDF's
    nearest step."""
    p = Fraction(p).limit_denominator(1000)
    cumulative, steps = Fraction(0), []
    for value, prob in dist:
        cumulative += prob
        steps.append((value, cumulative))
    q = next(v for v, cum in steps if cum >= p)
    return q, min(abs(cum - p) for _, cum in steps)


def _want(dist, levels):
    # With B = 4999 resamples the (B + 1) p-th smallest refit is the
    # ideal p quantile unless p is near a step of the CDF: each level
    # here is at least five standard errors of the resamples' empirical
    # CDF from every step.
    out = []
    for p in levels:
        q, margin = _ideal_quantile(dist, p)
        assert margin >= 5 * np.sqrt(p * (1 - p) / B)
        out.append(float(q))
    return out


@pytest.mark.parametrize("p", [0.25, 0.5])
def test_quantile_cb_is_the_ideal_bootstraps_percentile_interval(p):
    dist = _ideal(lambda d: _quantile(d, Fraction(p)))
    want = _want(dist, (0.1, 0.9))
    model = KaplanMeier.fit(X4, c=C4)
    got = model.quantile_cb(
        p, alpha_ci=0.2, method="bootstrap", n_boot=B, random_state=21
    )
    np.testing.assert_array_equal(got, want)


def test_median_cb_is_quantile_cb_at_one_half():
    model = KaplanMeier.fit(X4, c=C4)
    kw = dict(alpha_ci=0.2, method="bootstrap", n_boot=99, random_state=3)
    np.testing.assert_array_equal(
        model.median_cb(**kw), model.quantile_cb(0.5, **kw)
    )
    assert model.median_cb(bound="lower", **kw) == model.quantile_cb(
        0.5, bound="lower", **kw
    )


@pytest.mark.parametrize("tau", [3])
def test_rmst_is_the_ideal_bootstraps_percentile_interval(tau):
    # Resamples that end before tau with their estimate above 0 (15 of
    # the 256) have no restricted mean to tau and are left out, with a
    # warning: the ideal distribution over the other 241.
    t = Fraction(tau).limit_denominator(10)
    dist = _ideal(lambda d: _area(d, t))
    assert (
        sum(
            1
            for d in itertools.product(range(4), repeat=4)
            if _area(d, t) is None
        )
        == 15
    )
    want = _want(dist, (0.1, 0.9))
    mean = sum(v * p for v, p in dist)
    sd = math.sqrt(sum((v - mean) ** 2 * p for v, p in dist))
    model = KaplanMeier.fit(X4, c=C4)
    with pytest.warns(UserWarning, match="before tau") as caught:
        got = model.rmst(
            tau, alpha_ci=0.2, method="bootstrap", n_boot=B, random_state=22
        )
    assert caught[0].filename == __file__
    np.testing.assert_array_equal([got["lower"], got["upper"]], want)
    assert got["rmst"] == model.mean(tau)
    assert got["tau"] == tau
    # The bootstrap standard error, the refits' standard deviation:
    # within 5% of the ideal one (its relative standard error at B = 4999
    # is about 1%).
    assert got["se"] == pytest.approx(sd, rel=0.05)
    with pytest.warns(UserWarning, match="before tau"):
        cb = model.mean_cb(
            tau, alpha_ci=0.2, method="bootstrap", n_boot=B, random_state=22
        )
    np.testing.assert_array_equal(cb, want)


def test_rmst_with_tau_inside_every_resample_warns_of_nothing():
    # Every resample of X4 reaches 1, so the area to 1 is 1 in each.
    model = KaplanMeier.fit(X4, c=C4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = model.rmst(1, method="bootstrap", n_boot=50, random_state=1)
    assert (got["lower"], got["upper"], got["se"]) == (1.0, 1.0, 0.0)


# ---------------------------------------------------------------------------
# Edges
# ---------------------------------------------------------------------------

X10 = [4.0, 7, 9, 13, 16, 21, 28, 33, 41, 50]
C10 = [0, 0, 1, 0, 0, 1, 0, 1, 0, 0]


def test_a_quantile_the_refits_do_not_reach_is_open():
    # Past the estimate's reach the refits' quantile is inf, and the
    # interval open on that side: NaN, as the other kinds give.
    model = KaplanMeier.fit(X10, c=[0, 0, 1, 0, 0, 1, 0, 1, 1, 1])
    assert model.qf(0.5) == 28.0
    got = model.quantile_cb(0.5, method="bootstrap", n_boot=50, random_state=1)
    assert np.isnan(got[1])
    assert np.isfinite(got[0])


def test_quantile_cb_outside_the_unit_interval_is_nan():
    model = KaplanMeier.fit(X10, c=C10)
    with pytest.warns(UserWarning):
        got = model.quantile_cb(
            [-0.1, 0.5, np.nan],
            method="bootstrap",
            n_boot=30,
            random_state=1,
        )
    assert np.isnan(got[0]).all() and np.isnan(got[2]).all()
    assert np.isfinite(got[1, 0])


def test_one_sided_quantile_is_the_end_of_two_sided_at_twice_alpha():
    model = KaplanMeier.fit(X10, c=C10)
    kw = dict(method="bootstrap", n_boot=99, random_state=4)
    two = model.quantile_cb([0.3, 0.5], alpha_ci=0.2, **kw)
    np.testing.assert_array_equal(
        model.quantile_cb([0.3, 0.5], bound="lower", alpha_ci=0.1, **kw),
        two[:, 0],
    )
    np.testing.assert_array_equal(
        model.quantile_cb([0.3, 0.5], bound="upper", alpha_ci=0.1, **kw),
        two[:, 1],
    )


@pytest.mark.parametrize("name", ["NelsonAalen", "FlemingHarrington"])
def test_other_estimators_bootstrap_their_own_summaries(name):
    model = getattr(sp, name).fit(X10, c=C10)
    kw = dict(method="bootstrap", n_boot=60, random_state=5)
    q = model.quantile_cb(0.5, **kw)
    assert q[0] <= model.qf(0.5) <= q[1]
    r = model.rmst(30, **kw)
    assert r["lower"] <= r["rmst"] <= r["upper"]


def test_turnbull_summaries_bootstrap():
    model = sp.Turnbull.fit(
        [[0, 2], [1, 3], [2, 5], [3, 4], [4, 8], [5, 9], [6, 10], [7, 12]]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the refits' EM warnings
        q = model.quantile_cb(
            0.5, method="bootstrap", n_boot=30, random_state=1
        )
        r = model.rmst(8, method="bootstrap", n_boot=30, random_state=1)
    assert np.isfinite(q).all()
    assert r["lower"] <= r["upper"]


def test_the_summaries_of_a_seed_repeat():
    model = KaplanMeier.fit(X10, c=C10)
    kw = dict(method="bootstrap", n_boot=40)
    np.testing.assert_array_equal(
        model.mean_cb(30, random_state=8, **kw),
        model.mean_cb(30, random_state=np.random.default_rng(8), **kw),
    )


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "call",
    [
        lambda m: m.quantile_cb(0.5, method="bootstrap"),
        lambda m: m.median_cb(method="bootstrap"),
        lambda m: m.mean_cb(30, method="bootstrap"),
        lambda m: m.rmst(30, method="bootstrap"),
    ],
)
def test_weighted_and_dataless_models_refuse_the_bootstrap(call):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        weighted = KaplanMeier.fit(X10, c=C10, w=np.linspace(0.5, 2, 10))
    with pytest.raises(ValueError, match="weighted bootstrap"):
        call(weighted)
    restored = sp.from_dict(KaplanMeier.fit(X10, c=C10).to_dict())
    with pytest.raises(ValueError, match="does not carry") as info:
        call(restored)
    assert "method='wald'" in str(info.value)


@pytest.mark.parametrize("name", ["mean_cb", "rmst"])
def test_the_mean_has_no_empirical_likelihood_bound(name):
    model = KaplanMeier.fit(X10, c=C10)
    with pytest.raises(ValueError, match="empirical-likelihood") as info:
        getattr(model, name)(30, method="lr")
    assert "offers" not in str(info.value)


def test_n_boot_is_checked():
    model = KaplanMeier.fit(X10, c=C10)
    with pytest.raises(ValueError, match="'n_boot'"):
        model.rmst(30, method="bootstrap", n_boot=1)
    with pytest.raises(ValueError, match="'n_boot'"):
        model.quantile_cb(0.5, method="bootstrap", n_boot=0)


def test_tau_past_the_data_is_still_refused():
    model = KaplanMeier.fit(X10, c=[0, 0, 1, 0, 0, 1, 0, 1, 0, 1])
    with pytest.raises(ValueError, match="tau"):
        model.rmst(60, method="bootstrap")


def test_bca_is_refused_on_the_summaries():
    model = KaplanMeier.fit(X10, c=C10)
    with pytest.raises(ValueError, match="no BCa bound"):
        model.quantile_cb(0.5, method="bca")
    with pytest.raises(ValueError, match="no BCa bound"):
        model.rmst(30, method="bca")
