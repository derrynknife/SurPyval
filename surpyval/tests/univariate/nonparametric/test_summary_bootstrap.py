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
from surpyval.utils.no_maximum import BootstrapRefitWarning

# Five units in four rows (the time 3 counted twice), the second
# censored. A row of count 2 is two units: drawing rows would give other
# intervals (noted at each test).
ROWS = [(1, 0, 1), (2, 1, 1), (3, 0, 2), (4, 0, 1)]
UNITS = [(x, c) for x, c, n in ROWS for _ in range(n)]
X5, C5, N5 = ([r[k] for r in ROWS] for k in range(3))
X4, C4 = [1, 2, 3, 4], [0, 1, 0, 0]
B = 4999


def _steps(units):
    """The Kaplan-Meier steps (time, survival) of ``units``, (x, c)
    pairs with repeats, in exact arithmetic."""
    S = Fraction(1)
    out = []
    for u in sorted({x for x, _ in units}):
        r = sum(1 for x, _ in units if x >= u)
        d = sum(1 for x, c in units if x == u and c == 0)
        S *= Fraction(r - d, r)
        out.append((u, S))
    return out


def _quantile(units, p):
    """inf{t: F(t) >= p}, inf where the estimate never reaches p."""
    for u, S in _steps(units):
        if 1 - S >= p:
            return Fraction(u)
    return math.inf


def _area(units, tau):
    """The area under the estimate to ``tau``; None where ``tau`` is past
    the resample's last time with its estimate above 0 (not estimable)."""
    steps = _steps(units)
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
    """The ideal bootstrap distribution of ``statistic`` over all 5^5
    ordered draws of the units, each equally likely (Efron and
    Tibshirani 1993, section 6.2), among those that define it:
    (value, probability), and the count of those that do not."""
    G = Counter(
        statistic([UNITS[k] for k in drawn])
        for drawn in itertools.product(range(5), repeat=5)
    )
    undefined = G.pop(None, 0)
    total = sum(G.values())
    return sorted((v, Fraction(k, total)) for v, k in G.items()), undefined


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


def _want(dist, alpha_ci):
    # With B = 4999 resamples the (B + 1) p-th smallest refit is the
    # ideal p quantile unless p is near a step of the CDF: each level
    # here is at least five standard errors of the resamples' empirical
    # CDF from every step.
    out = []
    for p in (alpha_ci / 2, 1 - alpha_ci / 2):
        q, margin = _ideal_quantile(dist, p)
        assert margin >= 5 * np.sqrt(p * (1 - p) / B)
        out.append(float(q))
    return out


@pytest.mark.parametrize(
    "p, alpha_ci, want, wrong_level",
    [
        # The levels alpha_ci and 1 - alpha_ci would give [3, 3]
        (0.25, 0.3, [1.0, 3.0], [3.0, 3.0]),
        # ... [3, 3]; drawing rows, [1, 4]
        (0.5, 0.2, [3.0, 4.0], [3.0, 3.0]),
    ],
)
def test_quantile_cb_is_the_ideal_bootstraps_percentile_interval(
    p, alpha_ci, want, wrong_level
):
    dist, _ = _ideal(lambda units: _quantile(units, Fraction(p)))
    assert _want(dist, alpha_ci) == want
    assert [
        float(_ideal_quantile(dist, q)[0]) for q in (alpha_ci, 1 - alpha_ci)
    ] == wrong_level
    model = KaplanMeier.fit(X5, c=C5, n=N5)
    got = model.quantile_cb(
        p, alpha_ci=alpha_ci, method="bootstrap", n_boot=B, random_state=21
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


@pytest.mark.parametrize(
    "alpha_ci, want",
    [
        # Drawing rows would give [2, 3]
        (0.2, [2.2, 3.0]),
        # The levels alpha_ci and 1 - alpha_ci would give [2.6, 3]
        (0.3, [2.2, 3.0]),
    ],
)
def test_rmst_is_the_ideal_bootstraps_percentile_interval(alpha_ci, want):
    # Resamples that end before tau with their estimate above 0 (31 of
    # the 3125) have no restricted mean to tau and are left out, with a
    # warning giving the count: the ideal distribution over the others.
    dist, undefined = _ideal(lambda units: _area(units, Fraction(3)))
    assert undefined == 31
    assert _want(dist, alpha_ci) == want
    mean = sum(v * p for v, p in dist)
    sd = math.sqrt(sum((v - mean) ** 2 * p for v, p in dist))
    model = KaplanMeier.fit(X5, c=C5, n=N5)
    with pytest.warns(BootstrapRefitWarning, match="before tau") as caught:
        got = model.rmst(
            3,
            alpha_ci=alpha_ci,
            method="bootstrap",
            n_boot=B,
            random_state=22,
        )
    assert caught[0].filename == __file__
    # The count left out: Binomial(4999, 31/3125), mean 49.6 and standard
    # deviation 7.0, within five of them (holding each refit flat past its
    # data instead would leave none out).
    left_out = caught[0].message.failed
    assert caught[0].message.n_boot == B
    assert abs(left_out - B * 31 / 3125) <= 5 * math.sqrt(
        B * 31 / 3125 * (1 - 31 / 3125)
    )
    np.testing.assert_array_equal([got["lower"], got["upper"]], want)
    assert got["rmst"] == model.mean(3)
    assert got["tau"] == 3
    # The bootstrap standard error, the refits' standard deviation:
    # within 5% of the ideal one (its relative standard error at B = 4999
    # is about 1%).
    assert got["se"] == pytest.approx(sd, rel=0.05)
    with pytest.warns(UserWarning, match="before tau"):
        cb = model.mean_cb(
            3,
            alpha_ci=alpha_ci,
            method="bootstrap",
            n_boot=B,
            random_state=22,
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
def test_the_mean_keeps_its_empirical_likelihood_bound(name):
    # The Kaplan-Meier's (#1638) is there beside the bootstrap; the
    # Nelson-Aalen refuses it, as before, and offers the bootstrap.
    km = KaplanMeier.fit(X10, c=C10)
    assert np.all(
        np.isfinite(
            np.ravel(
                km.mean_cb(30, method="lr")
                if name == "mean_cb"
                else [km.rmst(30, method="lr")[k] for k in ("lower", "upper")]
            )
        )
    )
    na = sp.NelsonAalen.fit(X10, c=C10)
    with pytest.raises(ValueError, match="empirical likelihood") as info:
        getattr(na, name)(30, method="lr")
    assert "'bootstrap'" in str(info.value)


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


def test_an_end_beyond_every_refits_reach_is_open():
    # X4 at p = 0.75: 1 in 256 of the ideal resamples (unit 2, censored,
    # drawn four times) never reaches 0.75, so its quantile is inf; about
    # 19.5 of B = 4999 refits (standard deviation 4.4). The upper level
    # at alpha_ci = 0.002, the 4995th smallest of them, is among those
    # unless fewer than 5 were drawn (about 3.5 standard deviations
    # below): it is inf, the interval open there, NaN.
    model = KaplanMeier.fit(X4, c=C4)
    got = model.quantile_cb(
        0.75, alpha_ci=0.002, method="bootstrap", n_boot=B, random_state=23
    )
    assert np.isfinite(got[0]) and np.isnan(got[1])


def test_an_empty_query_is_empty():
    model = KaplanMeier.fit(X10, c=C10)
    got = model.quantile_cb([], method="bootstrap", n_boot=10, random_state=1)
    assert np.shape(got) == np.shape(model.quantile_cb([]))


def test_with_no_usable_refit_the_summaries_are_nan(monkeypatch):
    from surpyval._bootstrap import Resampling

    model = KaplanMeier.fit(X10, c=C10)

    def failing(weighted):
        def refit(resample):
            raise ValueError("no estimate")

        return Resampling(model.data["n"], refit)

    monkeypatch.setattr(model, "_case_resampling", failing)
    kw = dict(method="bootstrap", n_boot=5, random_state=1)
    with pytest.warns(UserWarning, match="5 of the 5 bootstrap refits"):
        q = model.quantile_cb(0.5, **kw)
    with pytest.warns(UserWarning, match="5 of the 5 bootstrap refits"):
        r = model.rmst(30, **kw)
    assert np.isnan(q).all()
    assert np.isnan([r["lower"], r["upper"], r["se"]]).all()


def test_a_weighted_turnbull_bootstraps_its_summaries_and_names_them():
    from surpyval.tests._helpers import fit_turnbull_quietly

    left = [0.0, 1, 2, 3, 4, 5]
    xi = np.c_[left, np.array(left) + 2]
    model = fit_turnbull_quietly(x=xi, w=[1.0, 2, 1, 0.5, 1, 1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q = model.median_cb(method="bootstrap", n_boot=30, random_state=1)
        r = model.rmst(4, method="bootstrap", n_boot=30, random_state=1)
    assert np.all(np.isfinite(q)) and r["lower"] <= r["upper"]
    for call, name in (
        (lambda: model.median_cb(), "median_cb(method='bootstrap'"),
        (lambda: model.rmst(4), "rmst(tau, method='bootstrap'"),
        (lambda: model.quantile_cb(0.5), "quantile_cb(p, method='bootstrap'"),
    ):
        with pytest.raises(ValueError, match="no variance formula") as info:
            call()
        assert name in str(info.value)


@pytest.mark.parametrize("name", ["mean_cb", "rmst"])
@pytest.mark.parametrize("tau", [None, 50.0, 60.0])
def test_the_bootstrap_of_the_mean_needs_tau_inside_the_data(name, tau):
    # The maintainer's ruling (11 Dec 2026): at or past the largest time
    # (50 here), the default included, many resamples have no restricted
    # mean to tau, so the bootstrap refuses, naming tau and that time.
    model = KaplanMeier.fit(X10, c=C10)
    with pytest.raises(ValueError, match="'tau' strictly inside") as info:
        getattr(model, name)(tau, method="bootstrap")
    message = str(info.value)
    assert "below the largest time 50" in message
    assert "method='wald'" in message
    if tau is not None and tau <= 50:
        # ... where the Wald bound takes tau up to the largest time
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert np.all(
                np.isfinite(
                    np.ravel(
                        model.mean_cb(tau)
                        if name == "mean_cb"
                        else [model.rmst(tau)[k] for k in ("lower", "upper")]
                    )
                )
            )


def test_inside_the_data_the_bootstrap_centres_on_the_estimate():
    model = KaplanMeier.fit(X10, c=C10)
    r = model.rmst(45, method="bootstrap", n_boot=200, random_state=2)
    assert r["rmst"] == model.mean(45)
    assert r["lower"] <= r["rmst"] <= r["upper"]


@pytest.mark.parametrize("n_short, refused", [(4, False), (5, True)])
def test_rmst_past_half_short_of_tau_is_refused(monkeypatch, n_short, refused):
    # The engine's past-half rule (#1752) under the residual rule, on
    # resamples given, not drawn: without the last unit (12) a resample
    # ends at 11, a censoring, with its estimate above 0, short of
    # tau = 11.5. Exactly half of 8 short is kept (left out and counted,
    # as before); one more is refused (nan), suggesting a smaller tau.
    from surpyval.tests._helpers import script_resamples, without
    from surpyval.utils.no_maximum import BootstrapRefitWarning

    x = np.arange(1.0, 13.0)
    c = np.zeros(12, int)
    c[10] = 1
    model = sp.KaplanMeier.fit(x, c=c)
    script_resamples(
        monkeypatch, without(11, 12, n_with=8 - n_short, n_without=n_short)
    )
    with pytest.warns(BootstrapRefitWarning) as caught:
        res = model.rmst(
            tau=11.5, method="bootstrap", n_boot=8, random_state=0
        )
    messages = [str(w.message) for w in caught]
    refusal = [m for m in messages if "refused (nan)" in m]
    if refused:
        assert np.isnan([res["lower"], res["upper"], res["se"]]).all()
        assert len(refusal) == 1
        assert "restricted mean to tau = 11.5" in refusal[0]
        assert "5 of the 8 kept refits" in refusal[0]
        assert "a smaller tau, or method='wald' or method='lr'" in refusal[0]
    else:
        assert np.isfinite([res["lower"], res["upper"]]).all()
        assert not refusal
        assert any(
            "4 of the 8 bootstrap resamples end before" in m for m in messages
        )
