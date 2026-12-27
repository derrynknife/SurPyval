"""``mcf_diff`` of two MCFs with a terminal event (``TerminalMCF``): the
score and its variance against a direct computation, unit by unit, by
derivatives in the units' weights; the jackknife variance of the permutation
and t references against estimates without each unit; the permutation p-value
against every split refitted; the reduction to the comparison without a
terminal event; and a group that the terminal event empties. The sizes of the
tests are in ``tests/calibration/test_coverage_terminal_mcf_diff.py`` and, of
the chi-squared one with many units, ``test_coverage_ghosh_lin.py``."""

import json
import warnings
from itertools import combinations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from surpyval.recurrent import (
    MCFDiffResult,
    NonParametricCounting,
    TerminalMCF,
    mcf_diff,
)
from surpyval.recurrent.nonparametric.mcf_diff import _TerminalPool
from surpyval.tests.recurrent.test_terminal_mcf import CASES, _histories


def _steps(d, times, weight):
    """The steps of the estimate at ``times``, the units at risk and the
    terminal survival just before, each unit counted ``weight[unit]``
    times, from the definition."""
    tl = d.get("tl", np.zeros(len(d["x"])))
    close = d["c"] == 1
    units, end = d["i"][close], d["x"][close]
    entry, dead = tl[close], d["terminal"][close] == 1
    w = np.array([weight[u] for u in units])
    row_w = np.array([weight[u] for u in d["i"]])
    survival, step, risk, before = 1.0, [], [], []
    for t in times:
        r = w[(entry < t) & (t <= end)].sum()
        events = row_w[(d["c"] == 0) & (d["x"] == t)].sum()
        ended = w[dead & (end == t)].sum()
        step.append(survival * events / r if r > 0 else 0.0)
        risk.append(r)
        before.append(survival)
        if r > 0:
            survival *= 1 - ended / r
    return tuple(np.array(v) for v in (step, risk, before))


@pytest.mark.parametrize("kw", CASES)
def test_score_and_variance_by_hand(kw):
    rng = np.random.default_rng(41)
    d = [_histories(rng, **kw), _histories(rng, **{**kw, "units": 30})]
    result = mcf_diff(*(TerminalMCF.fit(**v) for v in d), method="chi2")
    times = np.union1d(d[0]["x"], d[1]["x"])
    ones = [dict.fromkeys(np.unique(v["i"]).tolist(), 1.0) for v in d]
    step, risk, before = zip(
        *(_steps(v, times, one) for v, one in zip(d, ones, strict=True)),
        strict=True,
    )
    # A group the terminal event has emptied keeps its size at the time
    # of the last one.
    size: list = [[], []]
    for g in range(2):
        for r, s in zip(risk[g], before[g], strict=True):
            size[g].append(r / s if s > 0 else size[g][-1])
    size = [np.array(v) for v in size]
    both = (size[0] > 0) & (size[1] > 0)
    assert result.tau == times[both].max()
    w = np.zeros(times.size)
    w[both] = (size[0] * size[1] / (size[0] + size[1]))[both]
    score = np.sum(w * (step[0] - step[1]))
    variance, h = 0.0, 1e-5
    for v, one in zip(d, ones, strict=True):
        for u in one:
            up, down = (
                np.sum(w * _steps(v, times, {**one, u: 1.0 + e})[0])
                for e in (h, -h)
            )
            variance += ((up - down) / (2 * h)) ** 2
    test = result.tests["constant"]
    assert_allclose(test["score"], score, rtol=1e-10)
    assert_allclose(test["score_var"], variance, rtol=1e-6)
    assert_allclose(test["statistic"], score**2 / variance, rtol=1e-6)


def _units(d):
    """Each unit's entry, end, terminal event and event times."""
    tl = d.get("tl", np.zeros(len(d["x"])))
    out = []
    for u in np.unique(d["i"]):
        close = (d["i"] == u) & (d["c"] == 1)
        events = d["x"][(d["i"] == u) & (d["c"] == 0)]
        out.append((tl[close][0], d["x"][close][0], d["terminal"][close][0]))
        out[-1] += (events,)
    return out


def _estimate(units, times, without=None):
    """The steps of the mean at ``times`` and the group's size, from the
    definition, one time and one unit at a time. ``without`` leaves out a
    unit, except where it is the only one at risk."""
    survival, step, size = 1.0, [], []
    for t in times:
        at_risk = [k for k, u in enumerate(units) if u[0] < t <= u[1]]
        size.append(len(at_risk) / survival if survival > 0 else size[-1])
        used = [k for k in at_risk if k != without] or at_risk
        events = sum(np.sum(units[k][3] == t) for k in used)
        ended = sum(units[k][2] for k in used if units[k][1] == t)
        step.append(survival * events / len(used) if used else 0.0)
        survival *= 1 - ended / len(used) if used else 1.0
    return np.array(step), np.array(size)


def _direct(a, b, times):
    """Per weight the score and each group's jackknife variance of its
    part of it: the mean estimated again without each of its units, the
    weights held. ``None`` where the groups have no time in common."""
    groups = (a, b)
    (step_a, size_a), (step_b, size_b) = (_estimate(g, times) for g in groups)
    both = (size_a > 0) & (size_b > 0)
    if not both.any():
        return None
    w = np.where(
        both,
        1 / (1 / np.where(both, size_a, 1) + 1 / np.where(both, size_b, 1)),
        0,
    )
    tau, out = times[both].max(), {}
    for name, ww in (("constant", w), ("linear", w * (tau - times) / tau)):
        parts = []
        for g in groups:
            left = np.array(
                [np.sum(ww * _estimate(g, times, k)[0]) for k in range(len(g))]
            )
            spread = np.sum((left - left.mean()) ** 2)
            parts.append((len(g) - 1) / len(g) * spread)
        out[name] = (np.sum(ww * (step_a - step_b)), *parts)
    return out


@pytest.mark.parametrize("sizes", [(6, 8), (3, 2), (1, 5)])
@pytest.mark.parametrize("kw", CASES)
def test_the_jackknife_variance_leaves_each_unit_out(kw, sizes):
    # The observed split and seven random ones: a split can leave a group
    # with one survivor, or with none before the other's follow-up ends
    rng = np.random.default_rng(45)
    d = [_histories(rng, **{**kw, "units": n}) for n in sizes]
    fits = [TerminalMCF.fit(**v) for v in d]
    times = np.union1d(fits[0].x, fits[1].x)
    pool = _TerminalPool(*(m._histories for m in fits), times)
    units = _units(d[0]) + _units(d[1])
    splits = [pool.observed]
    splits += [rng.permutation(pool.observed) for _ in range(7)]
    together = pool.studentised(np.array(splits, dtype=float))
    for row, in_a in enumerate(splits):
        want = _direct(
            [u for u, mine in zip(units, in_a, strict=True) if mine],
            [u for u, mine in zip(units, in_a, strict=True) if not mine],
            times,
        )
        got = pool.tests(in_a)
        if want is None:
            assert got is None and together["constant"][row] == 0
            continue
        for name, (score, v_a, v_b) in want.items():
            assert_allclose(got[name][0], score, atol=1e-12)
            assert_allclose(got[name][1], (v_a, v_b), rtol=1e-10, atol=1e-14)
            if v_a + v_b > 1e-14:
                t = abs(score) / np.sqrt(v_a + v_b)
                assert_allclose(together[name][row], t, atol=1e-10)
            else:
                seen = together[name][row]
                assert seen == (0 if abs(score) < 1e-12 else np.inf)


def _chosen(d, keep):
    """The arrays of the units ``keep``, a list of (group, unit)."""
    rows = [
        {key: v[d[g]["i"] == u] for key, v in d[g].items()} for g, u in keep
    ]
    for k, r in enumerate(rows):
        r["i"] = np.full(r["x"].size, k)
    return {key: np.concatenate([r[key] for r in rows]) for key in rows[0]}


@pytest.mark.parametrize("kw", CASES)
def test_the_permutation_p_value_counts_every_split_of_the_units(kw):
    # 4 units against 4: all 70 splits, each refitted, every unit with its
    # own events, terminal event and watch
    rng = np.random.default_rng(46)
    d = [_histories(rng, **{**kw, "units": 4}) for _ in range(2)]
    units = [(g, u) for g in range(2) for u in range(4)]
    seen = []
    for chosen in combinations(range(8), 4):
        a = [units[k] for k in chosen]
        b = [units[k] for k in range(8) if k not in chosen]
        fits = [TerminalMCF.fit(**_chosen(d, keep)) for keep in (a, b)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tests = mcf_diff(*fits, method="t").tests
        seen.append(
            [abs(v["score"]) / np.sqrt(v["score_var"]) for v in tests.values()]
        )
    result = mcf_diff(*(TerminalMCF.fit(**v) for v in d))
    assert result.method == "permutation"
    for test, own in zip(result.tests.values(), np.transpose(seen)):
        assert test["exact"] and test["arrangements"] == 70
        assert_allclose(test["statistic"], own[0] ** 2, rtol=1e-9)
        assert test["p_value"] == np.sum(own >= own[0] * (1 - 1e-9)) / 70


def test_random_splits_are_seeded_and_few_ones_give_t():
    rng = np.random.default_rng(47)
    fits = [TerminalMCF.fit(**_histories(rng, 9)) for _ in range(2)]
    one, two = (
        mcf_diff(*fits, n_perm=199, random_state=5).tests for _ in range(2)
    )
    assert one == two
    assert one["constant"]["arrangements"] == 199
    assert not one["constant"]["exact"]
    fits = [TerminalMCF.fit(**_histories(rng, 3)) for _ in range(2)]
    result = mcf_diff(*fits)
    assert result.tests["constant"]["reference"] == "t"
    assert result.p_value == mcf_diff(*fits, method="t").p_value
    with pytest.warns(UserWarning, match="leave method out"):
        mcf_diff(*fits, method="permutation")


@pytest.mark.parametrize("method", ["permutation", "t", "chi2"])
@pytest.mark.parametrize("kw", CASES)
def test_without_terminal_events_it_is_the_plain_comparison(kw, method):
    rng = np.random.default_rng(42)
    d = [_histories(rng, **kw, p_end=0.0) for _ in range(2)]
    ours = mcf_diff(
        *(TerminalMCF.fit(**v) for v in d), method=method, random_state=6
    )
    for v in d:
        del v["terminal"]
    plain = mcf_diff(
        *(NonParametricCounting.fit(**v) for v in d),
        method=method,
        random_state=6,
    )
    assert_allclose(ours.x, plain.x)
    assert_allclose(ours.difference, plain.difference, atol=1e-12)
    assert_allclose(ours.var, plain.var, rtol=1e-9, atol=1e-15)
    for name, test in plain.tests.items():
        assert ours.tests[name].pop("reference") == test.pop("reference")
        for key, value in test.items():
            assert_allclose(ours.tests[name][key], value, rtol=1e-9)
    assert plain.n_terminal is None and ours.n_terminal == [0, 0]


def test_a_group_the_terminal_event_empties_goes_on():
    # Group a: both units dead at 3, two events in all, so its mean is 1
    # from 2 on. Group b is followed to 10, with an event at 8 that a
    # comparison ending at 3 would not see.
    a = TerminalMCF.fit(
        [1, 3, 2, 3],
        i=[1, 1, 2, 2],
        c=[0, 1, 0, 1],
        terminal={1: 1, 2: 1},
    )
    b = TerminalMCF.fit(
        [8, 10, 10], i=[1, 1, 2], c=[0, 1, 1], terminal={1: 0, 2: 0}
    )
    result = mcf_diff(a, b)
    assert_allclose(result.diff([1, 5, 8, 10]), [0.5, 1.0, 0.5, 0.5])
    assert np.isnan(result.diff(10.1))
    assert result.tau == 10
    # Both groups weigh 2 units throughout: w = 1.
    assert_allclose(result.tests["constant"]["score"], 0.5)
    assert_allclose(result.var, np.where(result.x < 8, result.var, 0.125))


def test_both_groups_emptied():
    d = dict(x=[1, 3, 2, 4], i=[1, 1, 2, 2], c=[0, 1, 0, 1])
    a = TerminalMCF.fit(**d, terminal={1: 1, 2: 1})
    d["x"] = [1, 3, 2, 9]
    b = TerminalMCF.fit(**d, terminal={1: 1, 2: 1})
    result = mcf_diff(a, b)
    assert result.x.max() == 9 and result.diff(9) == 0


def test_result_prints_and_saves():
    rng = np.random.default_rng(43)
    a, b = (TerminalMCF.fit(**_histories(rng, 12)) for _ in range(2))
    result = mcf_diff(a, b, method="chi2")
    assert "Terminal events" in repr(result)
    assert "influence" in repr(result)
    result = mcf_diff(a, b)
    assert "permutation, 999 arrangements" in repr(result)
    assert "jackknife over the items" in repr(result)
    saved = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    back = MCFDiffResult.from_dict(saved)
    assert repr(back) == repr(result)
    # A result saved before the terminal events were counted
    del saved["n_terminal"]
    assert MCFDiffResult.from_dict(saved).n_terminal is None


def test_refusals():
    rng = np.random.default_rng(44)
    a, b = (TerminalMCF.fit(**_histories(rng, 12)) for _ in range(2))
    with pytest.raises(ValueError, match="'poisson' is not defined.*robust"):
        mcf_diff(a, b, test_variance="poisson")
    with pytest.raises(ValueError, match="n_perm"):
        mcf_diff(a, b, n_perm=0)
    with pytest.raises(ValueError, match="'model_b' carries no per-item"):
        mcf_diff(a, TerminalMCF.from_dict(b.to_dict()))


def test_diff_cb_of_two_terminal_mcf_ends_with_one_unit():
    """Two TerminalMCF have no jackknife, so diff_cb's default falls to
    the robust variance: from the first age with one unit alone it is
    NaN all the same (its numbers stay only where variance='robust' is
    asked for by name), and variance='jackknife' says why there is
    none."""
    x = [2, 5, 10, 3, 7, 9, 10, 1, 6, 8, 20, 25, 30, 40]
    i = [1] * 3 + [2] * 4 + [3] * 7
    c = [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1]
    a = TerminalMCF.fit(x, i=i, c=c, terminal=[0, 0, 1] + [0] * 11)
    b = TerminalMCF.fit(
        [4, 6, 30, 3, 12, 30],
        i=[1, 1, 1, 2, 2, 2],
        c=[0, 0, 1, 0, 0, 1],
        terminal=[0] * 6,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = mcf_diff(a, b)
    assert result.lone_from == 20
    with pytest.warns(UserWarning, match="one item alone"):
        bounds = result.diff_cb([5, 25, 30])
    assert np.isfinite(bounds[0]).all() and np.isnan(bounds[1:]).all()
    with pytest.warns(UserWarning, match="too narrow"):
        kept = result.diff_cb([25, 30], variance="robust")
    assert np.isfinite(kept).all()
    with pytest.raises(ValueError, match="two TerminalMCF has none"):
        result.diff_cb([5], variance="jackknife")
