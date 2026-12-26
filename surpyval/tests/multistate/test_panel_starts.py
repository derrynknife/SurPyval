"""Panel fits whose likelihood has several peaks: where the search starts,
and which of two answers with the states' names exchanged is given."""

import warnings

import numpy as np
import pytest

from surpyval import (
    LogNormal,
    PanelMultiState,
    PanelMultiStateRegression,
    ParametricPanelMultiState,
)
from surpyval.multistate import panel
from surpyval.multistate._mirrored import _exchanged, as_named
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
