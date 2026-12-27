"""Exponential transitions with moves known only to lie between two times: the
closed form of their likelihood, and the ceiling over every value of the
intensities (``surpyval.multistate._unknown_times_proof``)."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

import surpyval
from surpyval import Exponential, ParametricMultiState, Weibull
from surpyval.multistate import _unknown_times_proof as proof
from surpyval.multistate._interval import IntervalLikelihood

MOVES = [("a", "b"), ("a", "d"), ("b", "c"), ("b", "d")]


@pytest.fixture(autouse=True)
def _quietly():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _spells(seed, units, step):
    """Units followed from a through b; six moves in ten are found at the
    next multiple of ``step`` after they were made."""
    rng = np.random.default_rng(seed)
    x, e, state, tl, i = [], [], [], [], []
    for unit in range(units):
        t, now, since, clear = 0.0, "a", 0.0, 0.0
        while now in "ab":
            t += rng.exponential(2.0 if now == "a" else 1.5)
            first = rng.random() < 0.7
            to = ("b" if first else "d") if now == "a" else "cd"[int(first)]
            if t > 12:
                x.append([12.0, 12.0])
                e.append(None)
            else:
                low = np.floor(t / step) * step
                found = rng.random() < 0.6 and low >= clear
                x.append([low, low + step] if found else [t, t])
                e.append(to)
            state.append(now)
            tl.append(since)
            i.append(unit)
            if t > 12:
                break
            since, clear = np.mean(x[-1]), x[-1][1]
            t, now = clear, to
    return np.array(x), e, state, tl, i


def _read(model):
    data = model._data
    lik = IntervalLikelihood(
        data, model.clock, model._row_hazard(model._Z, True), [0.0] * 4
    )
    frm = data.tm.from_index()
    return proof.times_of(data, lik, np.unique(frm)), frm


@pytest.mark.parametrize("clock", ["forward", "reset"])
@pytest.mark.parametrize("seed, step", [(1, 0.5), (2, 1.5), (3, 3.0)])
def test_fits_are_proven_and_no_search_beats_them(seed, step, clock):
    model = ParametricMultiState.fit(
        *_spells(seed, 25, step),
        transitions=MOVES,
        dist=Exponential,
        clock=clock,
    )
    assert model.maximum == "verified"
    assert 0 <= model.maximum_gap <= 1e-6
    # the closed form is the likelihood
    d, frm = _read(model)
    rates = np.array([float(m.Hf(1.0)) for m in model._models()])
    total = np.bincount(frm, rates)[:2]
    data = model._data
    seen = np.array(
        [
            data.n[(data.g == a) & (data.h == b)].sum()
            for a, b in zip(frm, data.tm.to_index())
        ]
    )
    shares = float(seen @ np.log(rates / total[frm]))
    value, slope = proof.log_likelihood(d, total[None])
    assert value[0] + shares == pytest.approx(-model.neg_ll(), abs=1e-7)
    assert np.abs(slope * total).max() < 1e-3
    rng = np.random.default_rng(seed)
    for _ in range(4):
        found = minimize(
            lambda u: -proof.log_likelihood(d, np.exp(u)[None])[0][0],
            rng.normal(0, 1.5, 2),
            method="Nelder-Mead",
        )
        assert -found.fun <= value[0] + model.maximum_gap + 1e-9
    assert proof.shortfall(d, total * [1.0, 1.05]) is None
    restored = surpyval.from_dict(model.to_dict())
    assert restored.maximum_gap == model.maximum_gap


def test_two_peaks_and_the_higher_is_the_one_proven():
    # (random counts and widths, seed 0, the fourth looked at)
    n = np.array([3.0, 4.0, 2.0])
    width = np.array([1.151, 0.328, 0.251])
    least = np.array([0.0199, 0.0773])
    d = proof.Times(
        np.array([10.0, 11.0]),
        np.array([least[0], least[1] + n @ width]),
        least,
        n,
        width,
        np.tile([1.0, -1.0], (3, 1)),
    )
    peaks = []
    for start in ((2.2, 13.8), (8.9, 2.6)):
        found = minimize(
            lambda u: -proof.log_likelihood(d, np.exp(u)[None])[0][0],
            np.log(start),
            method="Nelder-Mead",
            options=dict(xatol=1e-9, fatol=1e-13),
        )
        peaks.append((-found.fun, np.exp(found.x)))
    assert peaks[0][0] > peaks[1][0] + 1
    assert np.max(np.abs(np.log(peaks[0][1] / peaks[1][1]))) > 1
    assert proof.shortfall(d, peaks[0][1]) is not None
    assert proof.shortfall(d, peaks[1][1]) is None


def test_no_value_is_above_a_ceiling():
    rng = np.random.default_rng(7)
    for _ in range(30):
        k = int(rng.integers(1, 6))
        turn = np.zeros((k, 3))
        turn[np.arange(k), rng.integers(0, 3, k)] = 1
        for row in turn:
            row[rng.integers(3)] -= 1
        d = proof.Times(
            rng.integers(1, 9, 3).astype(float),
            rng.exponential(5, 3),
            np.ones(3),
            rng.integers(1, 5, k).astype(float),
            rng.exponential(2, k) + 0.01,
            turn,
        )
        c = np.exp(rng.normal(0, 1, 3))
        half = c * rng.uniform(0, 0.7, 3)
        value, slope = proof.log_likelihood(d, c[None])
        spread = np.abs(turn) @ half
        top = value[0] + np.abs(slope[0]) @ half
        top += float(d.n @ (spread * d.width) ** 2) / 24
        at = c + half * rng.uniform(-1, 1, (200, 3))
        assert proof.log_likelihood(d, at)[0].max() <= top + 1e-9


def test_what_is_not_proven():
    spells = _spells(4, 25, 1.5)
    model = ParametricMultiState.fit(
        *spells, transitions=MOVES, dist=Weibull, clock="reset"
    )
    assert model.maximum != "verified" and model.maximum_gap is None
    # No unit is known to have been in a state for any time
    d = proof.Times(
        *(np.ones(1),) * 2, np.zeros(1), *(np.ones(1),) * 2, np.ones((1, 1))
    )
    assert proof.shortfall(d, np.ones(1)) is None


def test_a_state_that_is_never_left_is_not_proven():
    d = proof.Times(
        moves=np.array([3.0, 2.0]),
        known=np.array([4.0, 5.0]),
        least=np.array([4.0, 5.0]),
        n=np.zeros(1),
        width=np.ones(1),
        turn=np.zeros((1, 2)),
    )
    best = d.moves / d.least
    assert proof.shortfall(d, best) is not None
    for never in (
        d._replace(moves=np.array([3.0, 0.0])),
        d._replace(least=np.array([4.0, 0.0])),
    ):
        assert proof.shortfall(never, best) is None
