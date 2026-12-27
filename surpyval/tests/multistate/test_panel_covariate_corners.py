"""Likelihood-ratio bounds of ``PanelMultiStateRegression`` on a function
whose extreme over the region is far from the estimate (#2029): an
intensity near 0 at one covariate value and ordinary at another, or a
place that only another state's search is led to.

Each case has a point (log intensities, then the coefficients) that the
likelihood written out here, each gap's factor from ``expm``, puts in the
region; the bound has to reach at least the function there. The data are
the simulated studies of the survey, of 25 to 45 subjects.
"""

import warnings

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.stats import chi2

from surpyval.multistate import PanelMultiStateRegression
from surpyval.multistate import _panel_bounds as bounds
from surpyval.utils.no_maximum import PASSED_CHECKS

MOVES = [("a", "b"), ("a", "c"), ("b", "a"), ("b", "c")]
Q0 = np.array([[-0.6, 0.5, 0.1], [0.3, -0.7, 0.4], [0, 0, 0]])


def _study(seed, p, n):
    """``n`` subjects with ``p`` covariates of 0, 0.5 or 1, visited up to
    four times after the first, their deaths timed exactly."""
    g = np.random.default_rng(seed)
    x, z, s, i = [], [], [], []
    for unit in range(n):
        zu = g.choice([0.0, 0.5, 1.0], size=p)
        Q = Q0 * np.exp(0.5 * zu[0] - (0.4 * zu[1] if p > 1 else 0))
        state, t = int(g.random() < 0.4), 0.0
        x.append(t), z.append(zu), s.append("abc"[state]), i.append(unit)
        for _ in range(4):
            gap = float(g.choice([0.5, 1.0, 1.5]))
            q = np.clip(expm(Q * gap)[state], 0, 1)
            state = int(g.choice(3, p=q / q.sum()))
            if state == 2:
                gap *= float(np.round(g.uniform(0.2, 0.95), 2))
            t += gap
            x.append(t), z.append(zu), s.append("abc"[state]), i.append(unit)
            if state == 2:
                break
    return x, np.array(z), s, i


def _fit(data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PanelMultiStateRegression.fit(
            *data, transitions=MOVES, exact_entry="c"
        )


def _generator(point, z):
    rates = np.exp(point[:4] + z @ point[4:].reshape(-1, 4))
    Q = np.zeros((3, 3))
    Q[0, 1], Q[0, 2], Q[1, 0], Q[1, 2] = rates
    return Q - np.diag(Q.sum(axis=1))


def _nll(point, data):
    x, Z, s, i = data
    total = 0.0
    for k in range(len(x) - 1):
        if i[k] != i[k + 1]:
            continue
        Q = _generator(point, Z[k])
        P = expm(Q * (x[k + 1] - x[k]))["abc".index(s[k])]
        end = "abc".index(s[k + 1])
        total += np.log(P[end] if end < 2 else P[:2] @ Q[:2, 2])
    return -total


def _natural(model):
    params = np.array(model.params, dtype=float)
    return np.r_[np.log(params[:4]), params[4:]]


def _quiet(call):
    # (every such bound says that it may stop short)
    with pytest.warns(RuntimeWarning, match="may stop short"):
        return call()


CASES = {
    # 'a -> c' near 0 at z = 0 (a rate of e^-25), 0.54 at z = 1; the bound
    # was 0.0203
    "a rate near 0 at one covariate value": (
        (101, 1, 45),
        ("b", 4.0, 0),
        [1.618, -25.1445, 1.5289, -0.5969, -3.7246, 24.528, -3.5543, 0.7195],
        0.0203,
    ),
    # with two covariates; the bound was 0.590
    "a rate near 0 at one corner of two": (
        (122, 2, 45),
        ("c", 4.0, 0),
        [0.822, -0.488, 1.8215, -2.6896, 0.6946, -1.3335, -0.3543, 1.0406]
        + [-2.6788, -23.3284, -3.9572, 1.5262],
        0.590,
    ),
}


@pytest.mark.parametrize("case", list(CASES))
def test_a_probability_reaches_the_corners_of_the_covariates(case):
    study, (state, t, side), point, before = CASES[case]
    data, point = _study(*study), np.array(point)
    model = _fit(data)
    assert model.maximum == "not proven"
    deviance = 2 * (_nll(point, data) - _nll(_natural(model), data))
    # (the point is given to four decimals)
    assert deviance < chi2.isf(0.05, 1) + 1e-3
    z = np.r_[1.0, np.zeros(study[1] - 1)]
    first = [data[2][k] for k in range(len(data[0])) if data[0][k] == 0]
    start = np.array([first.count(v) for v in "abc"]) / len(first)
    there = (start @ expm(_generator(point, z) * t))["abc".index(state)]
    assert there < 0.9 * before
    out = _quiet(lambda: model.cb(t, Z=[z], state=state, method="lr"))
    assert out[side] == pytest.approx(there, rel=1e-3)
    # the starts kept on the model do not depend on what was asked before
    other = _fit(data)
    for asked in ("a", state):
        again = _quiet(lambda: other.cb(t, Z=[z], state=asked, method="lr"))
    np.testing.assert_allclose(again, out, rtol=1e-8)


def test_a_stay_reaches_the_place_of_another_states_end():
    # The upper bound was 0.978, silently before 0.34.
    data = _study(105, 1, 25)
    point = np.array(
        [-1.1748, -1.6309, -1.7531, -1.5739, 0.4118, 0.7257, 0.7663, 1.5996]
    )
    model = _fit(data)
    deviance = 2 * (_nll(point, data) - _nll(_natural(model), data))
    assert deviance < chi2.isf(0.05, 1)
    there = -1 / _generator(point, np.array([1.0]))[0, 0]
    out = _quiet(lambda: model.sojourn_cb("a", [1.0], method="lr"))
    assert there > 1.148
    assert out[1] == pytest.approx(there, rel=1e-3)
    one = _quiet(
        lambda: model.sojourn_cb(
            "a", [1.0], method="lr", alpha_ci=0.025, bound="upper"
        )
    )
    assert one == pytest.approx(out[1], rel=1e-6)


def test_the_corners_are_rows_of_the_data():
    # Two for one covariate and four for two; with three, the furthest
    # row each way in each. Each holds its intensity near 0.
    for p, count in ((1, 2), (2, 4), (3, 6)):
        rng = np.random.default_rng(2029)
        x, z, s, i = _study(101, 1, 45)
        units = rng.normal(size=(45, p))
        model = _fit((x, units[np.array(i)], s, i))
        corners = bounds._corners(model)
        assert bounds._corners(model) is corners
        assert len(corners) <= 4 * count
        for deviance, point in corners:
            assert deviance >= -1e-6 or model.maximum not in PASSED_CHECKS
            rates = bounds._Closed(model).rows @ point
            assert np.min(rates) <= bounds._ABSENT + 1e-6


def _exchange(seed):
    """Subjects with one covariate of 0, 0.5 or 1, visited many times, in a
    model whose fastest exchange the visits do not bound."""
    g = np.random.default_rng(seed)
    n, p = int(g.integers(18, 46)), 1 + int(g.random() < 0.35)
    few, normal = g.random() < 0.5, g.random() < 0.35
    moves = [(0, 1, 0.5), (0, 2, 0.12), (1, 0, 0.3), (1, 2, 0.4)]
    B = g.normal(0, 0.7, (p, 4))
    g.random()
    x, Z, s, i = [], [], [], []
    for u in range(n):
        z = (
            g.normal(size=p).round(2)
            if normal
            else g.choice([0.0, 0.5, 1.0], size=p)
        )
        Q = np.zeros((3, 3))
        for h, (a, b, q) in enumerate(moves):
            Q[a, b] = q * np.exp(z @ B[:, h])
        Q -= np.diag(Q.sum(1))
        st, t = int(g.random() < 0.3), 0.0
        x.append(t), Z.append(z), s.append("abc"[st]), i.append(u)
        visits = g.integers(2, 4) if few else g.integers(5, 9)
        for _ in range(int(visits)):
            gap = float(g.choice([0.5, 1.0, 1.5]))
            chance = np.clip(expm(Q * gap)[st], 0, 1)
            st = int(g.choice(3, p=chance / chance.sum()))
            t += gap
            x.append(t), Z.append(z), s.append("abc"[st]), i.append(u)
            if st == 2:
                break
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = PanelMultiStateRegression.fit(
            x, np.array(Z), s, i, transitions=MOVES
        )
    return model, np.zeros(p)


def test_a_fast_exchange_is_still_a_start():
    # Started from the corners alone the lower bound was 0.4013: a fast
    # exchange between "a" and "b", which the profile of one intensity
    # leads to, is at no corner. Asked with other times it is the same.
    model, z = _exchange(720)
    ask = {"Z": [z], "state": "b", "method": "lr"}
    ask |= {"alpha_ci": 0.1, "bound": "lower"}
    out = _quiet(lambda: model.cb(2.0, **ask))
    np.testing.assert_allclose(out, 0.323016, rtol=1e-4)
    curve = _quiet(lambda: model.cb([5.0, 2.0], **ask))
    np.testing.assert_allclose(curve[1], out, rtol=1e-8)


def test_a_curve_may_start_where_the_time_does():
    # No time has passed: the share that starts in the state, whatever the
    # intensities.
    data = _study(101, 1, 25)
    model = _fit(data)
    first = [data[2][k] for k in range(len(data[0])) if data[0][k] == 0]
    share = first.count("b") / len(first)
    ask = {"Z": [[1.0]], "state": "b", "method": "lr"}
    out = _quiet(lambda: model.cb([0.0, 1.0], **ask))
    np.testing.assert_allclose(out[0], share, rtol=1e-6)
    assert 0 < out[1, 0] < out[1, 1] < 1
