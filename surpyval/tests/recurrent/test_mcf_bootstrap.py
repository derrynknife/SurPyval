"""``mcf_cb(method='bootstrap')`` of ``NonParametricCounting`` and
``CauseSpecificMCF`` (#1637, D3).

The case bootstrap of recurrent events (Efron and Tibshirani 1993, ch.
13; Davison and Hinkley 1997, section 3.5; Cook and Lawless 2007, section
3.7): the items drawn with replacement, each with all its rows, the MCF
refitted, and the percentile interval of the refits' MCF at each time.
Checked against the ideal bootstrap, enumerated in exact arithmetic on
three items, and the edges and refusals.
"""

import itertools
import warnings
from collections import Counter
from fractions import Fraction

import numpy as np
import pytest

import surpyval as sp
from surpyval.recurrent import CauseSpecificMCF, NonParametricCounting
from surpyval.recurrent.nonparametric.mcf import _item_resampling
from surpyval.utils.model_data import event_data

# Three items: their events (with a type each) and the end of observation.
ITEMS = {
    1: ([(2, "a"), (5, "b")], 6),
    2: ([(1, "b")], 4),
    3: ([(3, "a"), (4, "b"), (7, "a")], 8),
}
B = 4999


def _arrays():
    x, i, c, e = [], [], [], []
    for item, (events, end) in ITEMS.items():
        for t, kind in events:
            x.append(t)
            i.append(item)
            c.append(0)
            e.append(kind)
        x.append(end)
        i.append(item)
        c.append(1)
        e.append(None)
    return x, i, c, e


def _mcf(drawn, t, cause=None):
    """The Nelson-Aalen MCF at ``t`` of the items ``drawn`` (with
    repeats), in exact arithmetic: the sum over event times u <= t of the
    events (of ``cause``) at u over the items still observed at u; None
    past the resample's last time, where it is not defined."""
    items = [ITEMS[k] for k in drawn]
    if t > max(end for _, end in items):
        return None
    times = sorted({u for events, _ in items for u, _ in events})
    M = Fraction(0)
    for u in times:
        if u > t:
            break
        r = sum(1 for _, end in items if end >= u)
        d = sum(
            1
            for events, _ in items
            for v, kind in events
            if v == u and (cause is None or kind == cause)
        )
        M += Fraction(d, r)
    return M


def _ideal(t, cause=None):
    """The ideal bootstrap distribution of the MCF at ``t``: all 3^3
    ordered draws of the items, equally likely, among those that define
    it."""
    G = Counter(
        _mcf(drawn, t, cause)
        for drawn in itertools.product(ITEMS, repeat=len(ITEMS))
    )
    G.pop(None, None)
    total = sum(G.values())
    return sorted((v, Fraction(k, total)) for v, k in G.items())


def _want(dist, levels):
    # With B = 4999 resamples the (B + 1) p-th smallest refit is the
    # ideal p quantile unless p is near a step of the CDF: each level
    # here is at least five standard errors of the resamples' empirical
    # CDF from every step (B a little smaller where some resamples do
    # not reach t).
    out = []
    for p in levels:
        cumulative, steps = Fraction(0), []
        for value, prob in dist:
            cumulative += prob
            steps.append((value, cumulative))
        q = next(v for v, cum in steps if cum >= Fraction(p))
        margin = min(abs(cum - Fraction(p)) for _, cum in steps)
        assert margin >= 5 * np.sqrt(p * (1 - p) / (0.9 * B))
        out.append(float(q))
    return out


@pytest.mark.parametrize("t", [2.5, 4.5, 6.5])
def test_mcf_cb_is_the_ideal_bootstraps_percentile_interval(t):
    x, i, c, _ = _arrays()
    model = NonParametricCounting.fit(x, i=i, c=c)
    want = _want(_ideal(t), (0.1, 0.9))
    got = model.mcf_cb(
        t, alpha_ci=0.2, method="bootstrap", n_boot=B, random_state=31
    )
    # (the estimate sums d / r in floating point: to an ulp)
    np.testing.assert_allclose(got, want, rtol=1e-14, atol=0)


def test_the_enumeration_by_hand():
    # At 2.5: the MCF is 1/r at 1 (item 2's event) plus 1/r at 2 (item
    # 1's), over the items drawn; all three drawn once gives 1/3 + 1/3.
    assert _mcf((1, 2, 3), 2.5) == Fraction(2, 3)
    assert _mcf((2, 2, 2), 2.5) == 1
    assert _mcf((2, 2, 2), 4.5) is None  # item 2 ends at 4
    assert [float(v) for v, _ in _ideal(2.5)] == [0, 1 / 3, 2 / 3, 1]


@pytest.mark.parametrize("cause, t", [("a", 4.5), ("b", 6.5)])
def test_cause_specific_mcf_cb_is_the_ideal_bootstraps(cause, t):
    # The items are resampled with every row, of every cause: each
    # cause's MCF counts its own events over the shared risk set.
    x, i, c, e = _arrays()
    model = CauseSpecificMCF.fit(x, i=i, c=c, e=e)
    want = _want(_ideal(t, cause), (0.1, 0.9))
    got = model.mcf_cb(
        t,
        cause,
        alpha_ci=0.2,
        method="bootstrap",
        n_boot=B,
        random_state=32,
    )
    # (the estimate sums d / r in floating point: to an ulp)
    np.testing.assert_allclose(got, want, rtol=1e-14, atol=0)


# ---------------------------------------------------------------------------
# Edges
# ---------------------------------------------------------------------------

X = [3, 9, 20, 35, 56, 60, 11, 44, 60, 5, 30, 50]
I = [1, 1, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3]  # noqa: E741
C = [0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1]


def test_one_sided_is_the_end_of_two_sided_at_twice_alpha():
    model = NonParametricCounting.fit(X, i=I, c=C)
    kw = dict(method="bootstrap", n_boot=99, random_state=3)
    two = model.mcf_cb([10, 40], alpha_ci=0.2, **kw)
    np.testing.assert_array_equal(
        model.mcf_cb([10, 40], bound="lower", alpha_ci=0.1, **kw), two[:, 0]
    )
    np.testing.assert_array_equal(
        model.mcf_cb([10, 40], bound="upper", alpha_ci=0.1, **kw), two[:, 1]
    )


def test_outside_the_data_and_with_a_support():
    model = NonParametricCounting.fit(X, i=I, c=C)
    kw = dict(method="bootstrap", n_boot=30, random_state=4)
    got = model.mcf_cb([-1.0, 1.0, np.nan, 70.0], **kw)
    assert np.isnan(got[0]).all() and np.isnan(got[2:]).all()
    np.testing.assert_array_equal(got[1], [0.0, 0.0])
    model.set_support(-5, 100)
    got = model.mcf_cb([-1.0, 60.0, 70.0, 120.0], **kw)
    np.testing.assert_array_equal(got[0], [0.0, 0.0])
    np.testing.assert_array_equal(got[2], got[1])
    assert np.isnan(got[3]).all()


def test_linear_reads_the_refits_linear_mcf():
    model = NonParametricCounting.fit(X, i=I, c=C)
    kw = dict(method="bootstrap", n_boot=50, random_state=5)
    got = model.mcf_cb([10, 40], interp="linear", **kw)
    assert np.all(got[:, 0] <= got[:, 1])
    assert np.all(np.isfinite(got))


def test_a_gapped_item_is_resampled_with_all_its_windows():
    # Item "u1" is observed over (0, 10] and (15, 30]: one unit, drawn
    # with both windows. The ideal bootstrap of the MCF at 25 over the
    # 3^3 draws of the items (one, u3 alone, ends before 25 and is left
    # out) has the CDF 0.0385, 0.1538, 0.3846, 0.6538, 0.8846, 1 at 1,
    # 4/3, 5/3, 2, 13/6, 7/3: its 0.2 and 0.8 quantiles are 5/3 and 13/6.
    # Drawing each window as a unit of its own would give 1.5 and 13/6.
    windows = {"u1": [(0, 10), (15, 30)], "u2": [(0, 30)], "u3": [(0, 8)]}
    events = {"u1": [3, 20], "u2": [11], "u3": [5]}

    def mcf(drawn, t):
        if t > max(b for k in drawn for _, b in windows[k]):
            return None
        M = Fraction(0)
        times = sorted({u for k in drawn for u in events[k]})
        for u in (u for u in times if u <= t):
            r = sum(1 for k in drawn if any(a < u <= b for a, b in windows[k]))
            M += Fraction(sum(events[k].count(u) for k in drawn), r)
        return M

    G = Counter(mcf(d, 25) for d in itertools.product(windows, repeat=3))
    G.pop(None)
    total = sum(G.values())
    cdf = np.cumsum([G[v] for v in sorted(G)]) / total
    np.testing.assert_allclose(
        cdf, np.array([1, 4, 10, 17, 23, 26]) / 26, rtol=1e-12
    )
    assert [G[v] for v in sorted(G)][:3] == [1, 3, 6]
    model = NonParametricCounting.fit(
        [3, 20, 11, 5], i=["u1", "u1", "u2", "u3"], windows=windows
    )
    # u2 is alone at risk at its event at 11 (u1 between its windows, u3
    # gone): that step is the same in every refit that has u2, so from
    # there the bounds are NaN, the bootstrap's too ...
    assert model.lone_from == 11
    with pytest.warns(UserWarning, match="one item alone"):
        got = model.mcf_cb(
            25, alpha_ci=0.4, method="bootstrap", n_boot=B, random_state=33
        )
    assert np.isnan(got).all()
    # ... and the refits themselves draw each item with all its windows.
    resampling = _item_resampling(
        event_data(model), NonParametricCounting._point_estimate
    )
    got = model._bootstrap_mcf_cb(
        np.array([25.0]), resampling, "two-sided", "step", 0.4, B, 33
    )
    np.testing.assert_allclose(
        np.ravel(got), [5 / 3, 13 / 6], rtol=1e-14, atol=0
    )


def test_an_empty_query_is_empty():
    model = NonParametricCounting.fit(X, i=I, c=C)
    got = model.mcf_cb([], method="bootstrap", n_boot=10, random_state=1)
    assert np.shape(got) == np.shape(model.mcf_cb([]))


def test_a_seed_repeats():
    model = NonParametricCounting.fit(X, i=I, c=C)
    kw = dict(method="bootstrap", n_boot=30)
    np.testing.assert_array_equal(
        model.mcf_cb([10, 40], random_state=7, **kw),
        model.mcf_cb([10, 40], random_state=np.random.default_rng(7), **kw),
    )


def test_a_cause_absent_from_a_resample_is_zero_there():
    # Item 2 alone has a "b" event at 1 and none of "a": a resample of
    # item 2 alone has an "a" MCF of 0, not a failed refit.
    x, i, c, e = _arrays()
    model = CauseSpecificMCF.fit(x, i=i, c=c, e=e)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = model.mcf_cb(
            1.5, "a", method="bootstrap", n_boot=200, random_state=1
        )
    np.testing.assert_array_equal(got, [0.0, 0.0])


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


def test_a_model_without_its_data_refuses_the_bootstrap():
    model = NonParametricCounting.fit(X, i=I, c=C)
    for restored in (
        sp.from_dict(model.to_dict()),
        NonParametricCounting.from_xrd(model.x, model.r, model.d),
    ):
        with pytest.raises(ValueError, match="does not carry") as info:
            restored.mcf_cb([10], method="bootstrap")
        assert "method='wald'" in str(info.value)
        assert np.all(np.isfinite(restored.mcf_cb([10])))
    x, i, c, e = _arrays()
    cs = sp.from_dict(CauseSpecificMCF.fit(x, i=i, c=c, e=e).to_dict())
    with pytest.raises(ValueError, match="does not carry"):
        cs.mcf_cb([3], "a", method="bootstrap")


@pytest.mark.parametrize(
    "method, match", [("lr", "likelihood"), ("bca", "BCa")]
)
def test_other_kinds_are_refused(method, match):
    model = NonParametricCounting.fit(X, i=I, c=C)
    with pytest.raises(ValueError, match=match):
        model.mcf_cb([10], method=method)


def test_the_arguments_are_checked():
    model = NonParametricCounting.fit(X, i=I, c=C)
    with pytest.raises(ValueError, match="'n_boot'"):
        model.mcf_cb([10], method="bootstrap", n_boot=1)
    with pytest.raises(ValueError, match="bound_type"):
        model.mcf_cb([10], method="bootstrap", bound_type="nope")
    with pytest.raises(ValueError, match="interp"):
        model.mcf_cb([10], method="bootstrap", interp="cubic")
