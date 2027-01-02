"""Panel fits whose likelihood has several peaks: where the search starts,
and which of two answers with the states' names exchanged is given."""

import warnings
from dataclasses import replace

import numpy as np
import pytest

from surpyval import (
    LogNormal,
    PanelMultiState,
    PanelMultiStateRegression,
    ParametricPanelMultiState,
    Weibull,
)
from surpyval.multistate import panel, parametric_panel
from surpyval.multistate._mirrored import _exchanged, as_named
from surpyval.multistate._starts import every_start
from surpyval.tests.multistate._misclassified import simulate

STATES = ("healthy", "ill", "dead")
MOVES = [
    ("healthy", "ill"),
    ("healthy", "dead"),
    ("ill", "healthy"),
    ("ill", "dead"),
]
BOTH = [("healthy", "ill"), ("ill", "healthy")]


@pytest.fixture(autouse=True)
def _quietly():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _visits(seed, units, first=(0.0, 1.0, 0.0)):
    rng = np.random.default_rng(seed)
    Q = np.array([[-0.4, 0.3, 0.1], [0.2, -0.5, 0.3], [0, 0, 0.0]])
    E = np.array([[0.8, 0.2, 0.0], [0.25, 0.75, 0.0], [0, 0, 1.0]])
    x, s, i, _ = simulate(rng, units, Q, E, np.array(first), STATES)
    return np.asarray(x), np.asarray(s), np.asarray(i)


def _fit(x, s, i, **kwargs):
    kwargs.setdefault("initial_probabilities", "estimate")
    return PanelMultiState.fit(
        x, s, i, transitions=MOVES, misclassification=BOTH, **kwargs
    )


def test_several_starts_are_never_worse_and_sometimes_better(monkeypatch):
    """Where every unit starts ill, twenty samples: the fit is nowhere below
    that of the first start alone, and above it for some."""
    better = 0
    for seed in range(20):
        data = _visits(seed, 12)
        many = _fit(*data)
        with monkeypatch.context() as patch:
            patch.setattr(panel, "_other_starts", lambda *a: [])
            one = _fit(*data)
        assert many.neg_ll() <= one.neg_ll() + 1e-6
        better += many.neg_ll() < one.neg_ll() - 0.1
    assert better >= 1


def test_a_state_is_mostly_recorded_as_itself():
    """No fit has both states recorded as the other more often than as
    themselves, as the same likelihood has them the right way about."""
    for seed in range(8):
        model = _fit(*_visits(100 + seed, 15, (0.6, 0.4, 0.0)))
        E = model.misclassification_matrix
        E = E() if callable(E) else E
        assert not (E[0, 1] > 0.5 and E[1, 0] > 0.5)


def _regression(seed=7):
    x, s, i = _visits(seed, 40, (0.6, 0.4, 0.0))
    z = np.random.default_rng(seed).normal(size=i.max() + 1)[i][:, None]
    return PanelMultiStateRegression.fit(
        x,
        z,
        s,
        i,
        transitions=MOVES,
        misclassification=BOTH,
        initial_probabilities="estimate",
        misclassification_covariates={pair: [0] for pair in BOTH},
        initial_covariates=[0],
    )


@pytest.mark.parametrize("covariates", [False, True])
def test_the_names_exchanged_have_the_same_likelihood(covariates):
    model = (
        _regression() if covariates else _fit(*_visits(3, 30, (0.5, 0.5, 0)))
    )
    lik = model._likelihood()
    rng = np.random.default_rng(3)
    for _ in range(5):
        theta = rng.normal(0, 1, lik.n_params)
        other = _exchanged(lik.hidden, lik.engine.layout, theta, 0, 1)
        assert np.max(np.abs(other - theta)) > 0.1
        assert lik.fun(other) == pytest.approx(lik.fun(theta), rel=1e-10)
        again = _exchanged(lik.hidden, lik.engine.layout, other, 0, 1)
        np.testing.assert_allclose(again, theta, atol=1e-10)
    # ... and of the two the one in which each is mostly itself is taken
    P = lik.engine.layout.P
    theta[P : P + 2] = 1.0, 2.0
    named = as_named(lik, theta)
    assert np.all(named[P : P + 2] < 0)
    np.testing.assert_array_equal(as_named(lik, named), named)


def test_names_that_cannot_be_exchanged_are_left():
    # Every unit starts healthy, so ill is another state than healthy
    model = _fit(*_visits(4, 20, (1.0, 0, 0)), initial_probabilities=None)
    lik = model._likelihood()
    theta = np.zeros(lik.n_params)
    theta[-2:] = 1.0
    np.testing.assert_array_equal(as_named(lik, theta), theta)


def _three_states(seed, units=15):
    """Units seen healthy, ill or dead, ill for a time of its own."""
    rng = np.random.default_rng(seed)
    x, s, i = [], [], []
    for unit in range(units):
        ill, dead = rng.weibull(2.5) * 4, rng.weibull(1.2) * 8
        path = [(min(ill, dead), "ill" if ill < dead else "dead")]
        if ill < dead:
            path.append((ill + rng.weibull(1.5) * 3, "dead"))
        t = 0.0
        while t < 9:
            past = sum(at <= t for at, _ in path)
            x.append(t)
            s.append(["healthy", *(state for _, state in path)][past])
            i.append(unit)
            t += rng.uniform(0.8, 2.2)
    return x, s, i


def test_a_start_from_the_half_way_moves(monkeypatch):
    """The search from exponential shapes alone ends 4.4 lower, and says
    that there is no finite maximum. (The third of the samples of seed 2001
    on, looked at in turn for one that differs.)"""
    data = _three_states(2003)
    kwargs = dict(
        transitions=[MOVES[0], MOVES[1], MOVES[3]],
        dist=LogNormal,
        clock="reset",
    )
    model = ParametricPanelMultiState.fit(*data, **kwargs)
    assert model.maximum == "not proven"
    monkeypatch.setattr(
        ParametricPanelMultiState, "_middle_starts", lambda *a: []
    )
    alone = ParametricPanelMultiState.fit(*data, **kwargs)
    assert model.neg_ll() < alone.neg_ll() - 4


def test_a_search_that_a_doubt_calls_for_is_not_for_ever(monkeypatch):
    """The first search is given an end after its first two grids, a quarter
    of their work again, and the others share what is left of half of it, but
    for a least each, their last steps and the looks at their ends: and one of
    them ends higher than the first here."""
    made = []

    class Work(parametric_panel._Work):
        def __init__(self, most=None, ends=False):
            super().__init__(most, ends)
            made.append(self)

        def first_done(self):
            super().first_done()
            if self.ends:
                assert self.most == int(1.25 * self.done)

    monkeypatch.setattr(parametric_panel, "_Work", Work)
    paths = ["abd", "bbd", "abd", "bd", "aad", "aabd"]
    paths += ["bbd", "bbd", "abbbd", "bd", "bbbd", "aaad"]
    x = [t for path in paths for t in range(len(path))]
    i = [k for k, path in enumerate(paths) for _ in path]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ParametricPanelMultiState.fit(
            x,
            list("".join(paths)),
            i,
            transitions=[("a", "b"), ("a", "d"), ("b", "d")],
            dist=Weibull,
        )
    first, *others = made
    assert first.ends and others
    left, least = first.for_others(), parametric_panel._AT_LEAST
    for work in others:
        assert not work.ends
        assert work.most == max(left, least)
        assert work.done < 2.5 * work.most
        left -= work.done
    assert model.maximum == "unverified"
    # (the first ends at 19.0)
    assert model.neg_ll() < 18.43


def _seen_at_the_end(seed, wrong=0.3):
    """Units in one state until their last visit, at which every move is
    seen, but for some readings of the other state."""
    rng = np.random.default_rng(seed)
    x, s, i = [], [], []
    for k in range(int(rng.integers(8, 16))):
        a = int(rng.integers(0, 2))
        states = [STATES[a]] * 4
        if rng.random() < wrong:
            states[int(rng.integers(1, 3))] = STATES[1 - a]
        states[3] = STATES[int(rng.integers(0, 3))]
        x += [0.0, 1.0, 2.0, 3.0]
        s += states
        i += [k] * 4
    return x, s, i


@pytest.mark.parametrize("seed", range(6))
def test_no_ordinary_fit_is_given_up_for_one_that_runs_off(seed, monkeypatch):
    data = _seen_at_the_end(seed)
    many = _fit(*data)
    monkeypatch.setattr(panel, "_other_starts", lambda *a: [])
    one = _fit(*data)
    assert many.neg_ll() <= one.neg_ll() + 1e-6
    if one.maximum == "not proven":
        assert many.maximum in ("not proven", "local maximum")
        assert np.max(many.params) < 1e6


def test_a_higher_end_that_ran_off_is_passed_over_and_told(monkeypatch):
    """As if every end but the first were where the likelihood has no
    maximum."""
    better = [_visits(seed, 12) for seed in range(20)]
    told = 0
    for data in better:
        many = _fit(*data)
        with monkeypatch.context() as patch:
            patch.setattr(panel, "_other_starts", lambda *a: [])
            one = _fit(*data)
        if not many.neg_ll() < one.neg_ll() - 0.1:
            continue
        if one.maximum != "not proven":
            continue
        level = -one.neg_ll()

        def off(self, theta):
            return -self.lik.fun(theta) <= level + 1e-4

        with monkeypatch.context() as patch:
            patch.setattr(panel._Usual, "__call__", off)
            with warnings.catch_warnings(record=True) as said:
                warnings.simplefilter("always")
                kept = _fit(*data)
        assert kept.neg_ll() == pytest.approx(one.neg_ll(), abs=1e-6)
        assert kept.maximum == "local maximum"
        assert any("A local maximum" in str(w.message) for w in said)
        told += 1
        break
    assert told


def test_nor_is_one_with_a_distribution_for_each_move(monkeypatch):
    """The second search is the higher one, and says that it ran off."""
    x, s, i = _visits(3, 15, (0.6, 0.4, 0.0))
    keep = s != "dead"
    data = dict(x=x[keep], s=s[keep], i=i[keep], transitions=MOVES[::2])
    search = ParametricPanelMultiState._search.__func__
    found = []

    def second_runs_off(cls, *args):
        joint = replace(search(cls, *args), maximum="not proven")
        found.append(joint)
        if len(found) == 2:
            joint = replace(
                joint,
                neg_ll=found[0].neg_ll - 1.0,
                maximum="no finite maximum",
            )
        return joint

    monkeypatch.setattr(
        ParametricPanelMultiState, "_search", classmethod(second_runs_off)
    )
    with every_start():
        model = ParametricPanelMultiState.fit(**data, dist=LogNormal)
    assert len(found) == 2
    assert model.neg_ll() == pytest.approx(found[0].neg_ll, abs=1e-6)
    assert model.maximum == "local maximum"


def test_gaps_near_0_are_taken_as_they_are(monkeypatch):
    """Worked out from each gap's own start they differ in the last places.
    (Where the search of these data ends is not asked: at a likelihood of
    21.773409, or at the limit of rates without end, 21.778000, by less than
    the last places, and so by the processor.)"""
    x = [
        0.29,
        1.02,
        2.22,
        3.39,
        4.09,
        0.17,
        1.02,
        2.32,
        3.06,
        4.26,
        0.09,
        1.38,
        2.35,
        3.22,
        4.26,
        0.33,
        1.07,
        2.07,
        3.02,
        4.2,
        0.18,
        1.08,
        2.36,
        3.39,
        4.4,
    ]
    s = [
        2,
        0,
        0,
        0,
        0,
        2,
        0,
        1,
        0,
        2,
        1,
        1,
        1,
        0,
        1,
        0,
        2,
        2,
        1,
        2,
        1,
        1,
        2,
        2,
        0,
    ]
    read, made = [], panel._Likelihood.__init__

    def kept(self, data, engine, U, scale, *rest):
        made(self, data, engine, U, scale, *rest)
        read.append((self.t0, self.t1, scale))

    monkeypatch.setattr(panel._Likelihood, "__init__", kept)
    PanelMultiState.fit(
        x,
        s,
        np.repeat(np.arange(len(x) // 5), 5),
        transitions=[(0, 1), (1, 2), (2, 0), (1, 0)],
    )
    visits = np.reshape(x, (-1, 5))
    assert read
    for t0, t1, scale in read:
        np.testing.assert_array_equal(t0, np.ravel(visits[:, :-1]) / scale)
        np.testing.assert_array_equal(t1, np.ravel(visits[:, 1:]) / scale)


def test_a_clean_stop_is_searched_again_on_request(monkeypatch):
    """A fit goes on from further starts where the first search left a doubt;
    of the others ``maximum_check()`` asks. Here as if there were none."""
    for seed in range(20):
        data = _visits(seed, 12)
        with monkeypatch.context() as patch:
            patch.setattr(panel, "_other_starts", lambda *a: [])
            one = _fit(*data)
        many = _fit(*data)
        if many.neg_ll() < one.neg_ll() - 0.1:
            break
    else:
        pytest.fail("no sample whose further starts end higher")
    monkeypatch.setattr(panel._Usual, "doubted", lambda self, theta: False)
    model = _fit(*data)
    assert model.neg_ll() == pytest.approx(one.neg_ll(), abs=1e-6)
    check = model.maximum_check()
    assert check.status == "beaten"
    assert check.by == pytest.approx(one.neg_ll() - many.neg_ll(), abs=1e-3)
    assert set(check.params) == set(many.covariance_names)
    # and where nothing is higher it says that it looked
    assert "ended no higher" in many.maximum_check().why


def test_a_second_search_only_after_a_doubt(monkeypatch):
    x, s, i = _visits(3, 15, (0.6, 0.4, 0.0))
    keep = s != "dead"
    data = dict(x=x[keep], s=s[keep], i=i[keep], transitions=MOVES[::2])
    search = ParametricPanelMultiState._search.__func__
    for said, searches in (("not proven", 1), ("unverified", 2)):
        found = []

        def as_said(cls, *args):
            joint = replace(search(cls, *args), maximum=said)
            found.append(joint)
            return joint

        with monkeypatch.context() as patch:
            patch.setattr(
                ParametricPanelMultiState, "_search", classmethod(as_said)
            )
            ParametricPanelMultiState.fit(**data, dist=LogNormal)
        assert len(found) == searches


@pytest.mark.parametrize("moves", [MOVES[::2], MOVES])
def test_a_fit_that_cannot_go_on_is_the_one_found(moves, monkeypatch):
    """As if the work were spent at once, and the search that goes on from an
    end that passed the checks could not be made: the end is the fit."""
    x, s, i = _visits(3, 15, (0.6, 0.4, 0.0))
    keep = s != "dead"
    data = dict(x=x[keep], s=s[keep], i=i[keep], transitions=moves)
    search, failed = ParametricPanelMultiState._search.__func__, []

    def spent(cls, *args):
        if len(args) < 7:
            failed.append(args)
            raise ValueError("no such search")
        joint = search(cls, *args)
        args[-1].most = 0
        return replace(joint, maximum="not proven")

    monkeypatch.setattr(
        ParametricPanelMultiState, "_search", classmethod(spent)
    )
    model = ParametricPanelMultiState.fit(**data, dist=LogNormal)
    assert failed and model.maximum == "not proven"
