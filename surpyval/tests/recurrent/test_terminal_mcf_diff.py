"""``mcf_diff`` of two MCFs with a terminal event (``TerminalMCF``): the
score and its variance against a direct computation, unit by unit, by
derivatives in the units' weights; the reduction to the comparison without
a terminal event; and a group that the terminal event empties. The size of
the test is in ``tests/calibration/test_coverage_ghosh_lin.py``."""

import json

import numpy as np
import pytest
from numpy.testing import assert_allclose

from surpyval.recurrent import (
    MCFDiffResult,
    NonParametricCounting,
    TerminalMCF,
    mcf_diff,
)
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
    result = mcf_diff(*(TerminalMCF.fit(**v) for v in d))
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


@pytest.mark.parametrize("kw", CASES)
def test_without_terminal_events_it_is_the_plain_comparison(kw):
    rng = np.random.default_rng(42)
    d = [_histories(rng, **kw, p_end=0.0) for _ in range(2)]
    ours = mcf_diff(*(TerminalMCF.fit(**v) for v in d))
    for v in d:
        del v["terminal"]
    plain = mcf_diff(
        *(NonParametricCounting.fit(**v) for v in d), method="chi2"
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
    result = mcf_diff(a, b)
    assert "Terminal events" in repr(result)
    assert "influence" in repr(result)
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
    for method in ("permutation", "t"):
        with pytest.raises(ValueError, match="is not built for two Terminal"):
            mcf_diff(a, b, method=method)
    with pytest.raises(ValueError, match="'model_b' carries no per-item"):
        mcf_diff(a, TerminalMCF.from_dict(b.to_dict()))
