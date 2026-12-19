"""``cb(method='bootstrap')`` of the non-parametric estimates (#1637, D3).

The case bootstrap's percentile interval (Efron 1981; Efron and
Tibshirani 1993, ch. 13): the units drawn with replacement, the estimate
refitted to each resample, and each bound the ``(B + 1) p``-th smallest
refit (Davison and Hinkley 1997, section 5.2.2). Checked against the
ideal bootstrap, enumerated in exact arithmetic on a tiny sample; against
the values ``bootstrap_cb`` gave (which it replaces) bit for bit; and the
edges and refusals.
"""

import itertools
import warnings
from collections import Counter
from fractions import Fraction

import numpy as np
import pytest

import surpyval as sp
from surpyval import KaplanMeier
from surpyval.tests._helpers import (
    TURNBULL_MIXED_CENSORING,
    fit_turnbull_quietly,
)

# ---------------------------------------------------------------------------
# The ideal bootstrap, enumerated
# ---------------------------------------------------------------------------

# Four units, the second censored.
X4 = [1, 2, 3, 4]
C4 = [0, 1, 0, 0]


def _product_limit(drawn, t):
    """The Kaplan-Meier estimate at ``t`` of the units ``drawn`` (indices
    into X4, with repeats), in exact arithmetic."""
    S = Fraction(1)
    for u in sorted({X4[i] for i in drawn if C4[i] == 0}):
        if u > t:
            break
        r = sum(1 for i in drawn if X4[i] >= u)
        d = sum(1 for i in drawn if X4[i] == u and C4[i] == 0)
        S *= Fraction(r - d, r)
    return S


def _ideal_quantile(t, p):
    """The ``p`` quantile, inf{s: G(s) >= p}, of the ideal bootstrap
    distribution G of the Kaplan-Meier estimate at ``t``: all 4^4 ordered
    resamples, each with probability 1/256 (Efron and Tibshirani 1993,
    section 6.2), and the distance of ``p`` from G's nearest step."""
    G = Counter()
    for drawn in itertools.product(range(4), repeat=4):
        G[_product_limit(drawn, t)] += Fraction(1, 256)
    cumulative = Fraction(0)
    steps = []
    for value in sorted(G):
        cumulative += G[value]
        steps.append((value, cumulative))
    q = next(v for v, cum in steps if cum >= p)
    margin = min(abs(cum - Fraction(p)) for _, cum in steps)
    return q, margin


@pytest.mark.parametrize(
    "t, bound, alpha_ci",
    [
        (1.5, "two-sided", 0.2),
        (3.5, "two-sided", 0.2),
        (3.5, "lower", 0.5),
        (3.5, "upper", 0.35),
    ],
)
def test_bootstrap_cb_is_the_ideal_bootstraps_percentile_interval(
    t, bound, alpha_ci
):
    # With B = 4999 resamples the (B + 1) p-th smallest refit is the ideal
    # bootstrap's p quantile unless p is near one of G's steps: each level
    # here is at least five standard errors of the resamples' empirical
    # CDF, sqrt(p (1 - p) / B), from every step.
    levels = {
        "two-sided": (alpha_ci / 2, 1 - alpha_ci / 2),
        "lower": (alpha_ci,),
        "upper": (1 - alpha_ci,),
    }[bound]
    want = []
    for p in levels:
        q, margin = _ideal_quantile(t, Fraction(p).limit_denominator(1000))
        assert margin >= 5 * np.sqrt(p * (1 - p) / 4999)
        want.append(float(q))
    model = KaplanMeier.fit(X4, c=C4)
    got = model.cb(
        t,
        bound=bound,
        alpha_ci=alpha_ci,
        method="bootstrap",
        n_boot=4999,
        random_state=11,
    )
    np.testing.assert_array_equal(np.atleast_1d(got), want)


def test_the_ideal_quantiles_by_hand():
    # The enumeration itself, by hand at t = 3.5: S* = 0 where unit 4 is
    # not drawn and unit 3 is (or neither 3 nor 4 is drawn with unit 1
    # ... ), and so on; the CDF of S*(3.5) at 0 is 66/256.
    assert _ideal_quantile(3.5, Fraction(1, 10))[0] == 0
    assert _ideal_quantile(3.5, Fraction(9, 10))[0] == Fraction(3, 4)
    assert _ideal_quantile(1.5, Fraction(1, 10))[0] == Fraction(1, 2)
    G0 = sum(
        1
        for drawn in itertools.product(range(4), repeat=4)
        if _product_limit(drawn, 3.5) == 0
    )
    assert G0 == 66


# ---------------------------------------------------------------------------
# The bounds bootstrap_cb gave, bit for bit
# ---------------------------------------------------------------------------

X10 = [4.0, 7, 9, 13, 16, 21, 28, 33, 41, 50]
C10 = [0, 0, 1, 0, 0, 1, 0, 1, 0, 0]

# bootstrap_cb's values at origin/dev 8c44d20 (the same constants as
# test_bootstrap_cb_is_unchanged_by_the_shared_resampling), computed on
# arm64. The Nelson-Aalen bounds pass through exp, whose last bit differs
# between C libraries, and both through the percentile's interpolation;
# the pins hold to rtol=1e-12, a thousand ulps, where a change in the
# resampling, the seed's use or the percentile moves a bound by more than
# 1e-3 relative (one draw of 50 is 2% of the distribution).
BEFORE = {
    "KaplanMeier": [
        [0.6275, 1.0],
        [0.371, 0.9],
        [0.12796875, 0.7805208333333334],
        [0.0, 0.5181250000000001],
    ],
    "NelsonAalen": [
        [0.689707044063311, 1.0],
        [0.45140564614856593, 0.9048374180359595],
        [0.25039494647819704, 0.7990096085669058],
        [0.1206189178544595, 0.5632460165845037],
    ],
}


@pytest.mark.parametrize("name", sorted(BEFORE))
def test_cb_bootstrap_gives_bootstrap_cbs_bounds(name):
    model = getattr(sp, name).fit(X10, c=C10)
    got = model.cb(
        [5, 15, 30, 45], method="bootstrap", n_boot=50, random_state=3
    )
    np.testing.assert_allclose(got, BEFORE[name], rtol=1e-12, atol=0)


def test_cb_bootstrap_gives_bootstrap_cbs_bounds_for_turnbull():
    turnbull = fit_turnbull_quietly(**TURNBULL_MIXED_CENSORING)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the refits' convergence warnings
        got = turnbull.cb(
            [2, 6, 9], method="bootstrap", n_boot=20, random_state=4
        )
    np.testing.assert_allclose(
        got,
        [
            [1.0, 1.0],
            [0.6960153870230569, 1.0],
            [0.014694763771294675, 0.18873157985132835],
        ],
        rtol=1e-12,
    )


@pytest.mark.parametrize(
    "name", ["KaplanMeier", "NelsonAalen", "FlemingHarrington"]
)
@pytest.mark.parametrize("bound", ["two-sided", "lower", "upper"])
def test_bootstrap_cb_is_deprecated_for_cb(name, bound):
    model = getattr(sp, name).fit(X10, c=C10)
    new = model.cb(
        [5, 15, 30],
        bound=bound,
        method="bootstrap",
        n_boot=30,
        random_state=2,
    )
    with pytest.warns(FutureWarning) as caught:
        old = model.bootstrap_cb(
            [5, 15, 30], bound=bound, n_boot=30, random_state=2
        )
    np.testing.assert_array_equal(old, new)
    message = str(caught[0].message)
    assert f"{name}.bootstrap_cb is deprecated" in message
    assert "v0.34" in message
    assert "cb(x, method='bootstrap'" in message
    assert caught[0].filename == __file__


# ---------------------------------------------------------------------------
# 'ff' and 'Hf', interp, and the edges
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["KaplanMeier", "NelsonAalen"])
def test_bounds_on_ff_and_Hf_are_the_survival_bounds_mapped(name):
    # The percentile interval respects monotone maps (Efron and
    # Tibshirani 1993, section 13.6): the same refits, mapped.
    model = getattr(sp, name).fit(X10, c=C10)
    q = [5, 15, 30, 45]
    kw = dict(method="bootstrap", n_boot=40, random_state=5)
    sf = model.cb(q, **kw)
    np.testing.assert_array_equal(model.cb(q, on="ff", **kw), 1 - sf[:, ::-1])
    with np.errstate(divide="ignore"):  # a lower bound of 0: H = inf
        Hf = 0.0 - np.log(sf[:, ::-1])
    np.testing.assert_array_equal(model.cb(q, on="Hf", **kw), Hf)
    lower = model.cb(q, bound="lower", **kw)
    np.testing.assert_array_equal(
        model.cb(q, on="ff", bound="upper", **kw), 1 - lower
    )
    np.testing.assert_array_equal(
        model.cb(q, on="Hf", bound="upper", **kw), 0.0 - np.log(lower)
    )


def test_one_sided_is_the_end_of_two_sided_at_twice_alpha():
    model = KaplanMeier.fit(X10, c=C10)
    kw = dict(method="bootstrap", n_boot=99, random_state=6)
    two = model.cb([15, 30], alpha_ci=0.2, **kw)
    np.testing.assert_array_equal(
        model.cb([15, 30], bound="lower", alpha_ci=0.1, **kw), two[:, 0]
    )
    np.testing.assert_array_equal(
        model.cb([15, 30], bound="upper", alpha_ci=0.1, **kw), two[:, 1]
    )


def test_linear_interp_reads_the_refits_at_the_estimates_times():
    # At the estimate's own times the linear bounds are the step bounds;
    # between two of them, the line between those.
    model = KaplanMeier.fit(X10, c=C10)
    kw = dict(method="bootstrap", n_boot=60, random_state=7)
    steps = model.cb([13.0, 16.0], **kw)
    linear = model.cb([13.0, 14.5, 16.0], interp="linear", **kw)
    np.testing.assert_allclose(linear[[0, 2]], steps, rtol=0, atol=1e-15)
    np.testing.assert_allclose(linear[1], steps.mean(axis=0), atol=1e-15)


def test_below_the_data_the_bounds_are_one_and_past_it_nan():
    model = KaplanMeier.fit(X10, c=C10)
    with pytest.warns(UserWarning, match="past"):
        got = model.cb(
            [1.0, 60.0], method="bootstrap", n_boot=20, random_state=1
        )
    np.testing.assert_array_equal(got[0], [1.0, 1.0])
    assert np.isnan(got[1]).all()


def test_a_seed_gives_the_same_bounds():
    model = KaplanMeier.fit(X10, c=C10)
    kw = dict(method="bootstrap", n_boot=30)
    a = model.cb([10, 20], random_state=9, **kw)
    b = model.cb([10, 20], random_state=np.random.default_rng(9), **kw)
    np.testing.assert_array_equal(a, b)


def test_weighted_turnbull_has_the_bootstrap_alone():
    left = [0.0, 1, 2, 3, 4, 5]
    xi = np.c_[left, np.array(left) + 2]
    model = fit_turnbull_quietly(x=xi, w=[1.0, 2, 1, 0.5, 1, 1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = model.cb([2, 4], method="bootstrap", n_boot=20, random_state=1)
    assert got.shape == (2, 2)
    with pytest.raises(ValueError, match="no variance formula"):
        model.cb([2, 4])
    with pytest.raises(ValueError, match="no variance formula"):
        model.cb([2, 4], method="lr")


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["KaplanMeier", "NelsonAalen", "FlemingHarrington"]
)
def test_a_weighted_estimate_refuses_the_bootstrap_naming_wald(name):
    model = getattr(sp, name).fit(X10, c=C10, w=np.linspace(0.5, 2, 10))
    with pytest.raises(ValueError, match="weighted bootstrap") as info:
        model.cb([10], method="bootstrap")
    assert "method='wald'" in str(info.value)


def test_a_model_without_its_data_refuses_the_bootstrap():
    model = KaplanMeier.fit(X10, c=C10)
    restored = sp.from_dict(model.to_dict())
    with pytest.raises(ValueError, match="does not carry") as info:
        restored.cb([10], method="bootstrap")
    assert "method='wald'" in str(info.value)
    with_data = sp.from_dict(model.to_dict(with_data=True))
    np.testing.assert_array_equal(
        with_data.cb([10], method="bootstrap", n_boot=20, random_state=1),
        model.cb([10], method="bootstrap", n_boot=20, random_state=1),
    )


@pytest.mark.parametrize("n_boot", [1, 0, 2.5, True, "200"])
def test_n_boot_is_checked(n_boot):
    model = KaplanMeier.fit(X10, c=C10)
    with pytest.raises(ValueError, match="'n_boot'"):
        model.cb([10], method="bootstrap", n_boot=n_boot)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"bound_type": "nope"}, "bound_type"),
        ({"dist": "t"}, "dist"),
        ({"on": "hf"}, "on"),
    ],
)
def test_the_other_arguments_are_still_checked(kwargs, match):
    model = KaplanMeier.fit(X10, c=C10)
    with pytest.raises(ValueError, match=match):
        model.cb([10], method="bootstrap", **kwargs)


def test_bca_is_refused():
    model = KaplanMeier.fit(X10, c=C10)
    with pytest.raises(ValueError, match="no BCa bound"):
        model.cb([10], method="bca")


# ---------------------------------------------------------------------------
# The unit is the item: a row with n = 2 is two units
# ---------------------------------------------------------------------------


def test_a_row_of_count_two_is_two_units():
    # x = 1, 2 (censored), 3, 3: as rows (1, 2, 3 with n = 2) or as four
    # units. Drawing units, the ideal bootstrap of S(1.5) is that of X4
    # above (the CDF 0.0039, 0.0508, 0.2617, 0.6836, 1 at 0, 1/4, 1/2,
    # 3/4, 1), whose 0.1 and 0.9 quantiles are 1/2 and 1; drawing rows,
    # it would be 1/3 and 1 (CDF 0.037, 0.148, ... at 0, 1/3, ...).
    units = [(1, 0), (2, 1), (3, 0), (3, 0)]

    def km(drawn, t):
        S = Fraction(1)
        for u in sorted({units[i][0] for i in drawn if units[i][1] == 0}):
            if u > t:
                break
            r = sum(1 for i in drawn if units[i][0] >= u)
            d = sum(1 for i in drawn if units[i][0] == u)
            S *= Fraction(r - d, r)
        return S

    G = Counter(
        km(drawn, 1.5) for drawn in itertools.product(range(4), repeat=4)
    )
    cdf = np.cumsum([G[v] for v in sorted(G)]) / 256
    np.testing.assert_allclose(
        cdf, [1 / 256, 13 / 256, 67 / 256, 175 / 256, 1]
    )
    model = KaplanMeier.fit([1, 2, 3], c=[0, 1, 0], n=[1, 1, 2])
    got = model.cb(
        1.5, alpha_ci=0.2, method="bootstrap", n_boot=4999, random_state=12
    )
    np.testing.assert_array_equal(got, [0.5, 1.0])


# ---------------------------------------------------------------------------
# More edges
# ---------------------------------------------------------------------------


def test_R_and_F_are_sf_and_ff():
    model = KaplanMeier.fit(X10, c=C10)
    kw = dict(method="bootstrap", n_boot=30, random_state=4)
    np.testing.assert_array_equal(
        model.cb([10, 20], on="R", **kw), model.cb([10, 20], **kw)
    )
    np.testing.assert_array_equal(
        model.cb([10, 20], on="F", **kw), model.cb([10, 20], on="ff", **kw)
    )


def test_a_missing_x_is_nan():
    model = KaplanMeier.fit(X10, c=C10)
    got = model.cb(
        [np.nan, 10.0], method="bootstrap", n_boot=30, random_state=4
    )
    assert np.isnan(got[0]).all() and np.isfinite(got[1]).all()


def test_with_a_support_the_bounds_follow_it():
    model = KaplanMeier.fit(X10, c=C10).set_support(0, 60)
    kw = dict(method="bootstrap", n_boot=30, random_state=4)
    got = model.cb([2.0, 50.0, 55.0, 70.0], on="ff", **kw)
    np.testing.assert_array_equal(got[0], [0.0, 0.0])
    np.testing.assert_array_equal(got[2], got[1])
    assert np.isnan(got[3]).all()


@pytest.mark.parametrize("interp", ["step", "linear", "cubic"])
def test_with_no_usable_refit_the_bounds_are_nan_with_warnings(
    interp, monkeypatch
):
    from surpyval._bootstrap import Resampling

    model = KaplanMeier.fit(X10, c=C10)

    def failing(weighted):
        def refit(resample):
            raise ValueError("no estimate")

        return Resampling(model.data["n"], refit)

    monkeypatch.setattr(model, "_case_resampling", failing)
    with pytest.warns(UserWarning) as caught:
        got = model.cb(
            [10.0, 20.0],
            interp=interp,
            method="bootstrap",
            n_boot=5,
            random_state=1,
        )
    assert got.shape == (2, 2) and np.isnan(got).all()
    messages = " ".join(str(w.message) for w in caught)
    assert "5 of the 5 bootstrap refits failed" in messages
    assert "Only 0 bootstrap refits" in messages


def test_a_weighted_turnbull_without_its_data_is_told_to_get_them_back():
    left = [0.0, 1, 2, 3, 4, 5]
    xi = np.c_[left, np.array(left) + 2]
    model = fit_turnbull_quietly(x=xi, w=[1.0, 2, 1, 0.5, 1, 1])
    restored = sp.from_dict(model.to_dict())
    for call in (
        lambda: restored.cb([2], method="bootstrap"),
        lambda: restored.cb([2]),
    ):
        with pytest.raises(ValueError) as info:
            call()
        message = str(info.value)
        assert "with_data=True" in message
        assert "Use method='wald'" not in message


def test_bootstrap_cb_wald_on_a_weighted_turnbull_does_not_name_cb():
    left = [0.0, 1, 2, 3, 4, 5]
    xi = np.c_[left, np.array(left) + 2]
    model = fit_turnbull_quietly(x=xi, w=[1.0, 2, 1, 0.5, 1, 1])
    with pytest.warns(FutureWarning):
        with pytest.raises(ValueError, match="no variance formula") as info:
            model.bootstrap_cb([2], method="wald")
    assert "normal-approximation" not in str(info.value)


@pytest.mark.parametrize("method", ["bca", "nope"])
def test_a_weighted_turnbull_refuses_other_kinds_by_name(method):
    left = [0.0, 1, 2, 3, 4, 5]
    xi = np.c_[left, np.array(left) + 2]
    model = fit_turnbull_quietly(x=xi, w=[1.0, 2, 1, 0.5, 1, 1])
    with pytest.raises(ValueError, match=f"got '{method}'") as info:
        model.cb([2], method=method)
    assert "bootstrap" in str(info.value)
