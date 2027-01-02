"""Exponential transitions and units seen only because they reached a state
by a cut-off (``surpyval.multistate._truncated_times_proof``)."""

import warnings

import numpy as np
import pytest
from scipy.integrate import dblquad

import surpyval
from surpyval import Exponential, ParametricMultiState, Weibull
from surpyval.multistate import _truncated_times_proof as proof

CHAIN = [("a", "b"), ("b", "c")]


@pytest.fixture(autouse=True)
def _quietly():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _spells(seed, units, side=False, whole=0):
    """Units that went from a to b to c by 6, and ``whole`` of them followed
    to 10 whatever they did; with ``side`` a and b can be left for d."""
    rng = np.random.default_rng(seed)
    rows, unit = [], 0
    while unit < units + whole:
        u, v = rng.exponential(1.0), rng.exponential(1.3)
        off = rng.exponential(4.0, 2) if side else np.full(2, np.inf)
        cut = 6.0 if unit < units else np.inf
        end = min(cut, 10.0)
        ok = u < off[0] and v < off[1] and u + v <= end
        if unit < units and not ok:
            continue
        t, into = min(u, off[0]), "b" if u < off[0] else "d"
        if t > end:
            rows.append((end, None, "a", 0.0, unit, cut))
        else:
            rows.append((t, into, "a", 0.0, unit, cut))
            if into == "b":
                s = t + min(v, off[1])
                last = "c" if v < off[1] else "d"
                last, s = (None, end) if s > end else (last, s)
                rows.append((s, last, "b", t, unit, cut))
        unit += 1
    x, e, state, tl, i, tr = map(list, zip(*rows))
    return dict(x=x, e=e, state=state, tl=tl, i=i, tr=tr, reached="c")


def test_the_chance_and_the_mean_times():
    value, mean = proof._log_chance(np.array([0.7, 1.9]), 1.5)

    def read(k):
        weight = [lambda u, v: 1.0, lambda u, v: u, lambda u, v: v][k]
        return dblquad(
            lambda v, u: weight(u, v) * np.exp(-0.7 * u - 1.9 * v),
            0,
            1.5,
            0,
            lambda u: 1.5 - u,
            epsabs=1e-12,
        )[0]

    whole = read(0)
    assert value == pytest.approx(np.log(whole), abs=1e-10)
    np.testing.assert_allclose(mean, [read(1) / whole, read(2) / whole])


def test_one_way_alone():
    def way(moves, start=0, end=2):
        return proof.only_way(*np.array(moves).T, start, end)

    assert way([(0, 1), (1, 2)]) == [0, 1]
    assert way([(0, 1), (1, 2), (0, 3), (1, 3)]) == [0, 1]
    assert way([(0, 1), (1, 2), (0, 2)]) is None
    assert way([(0, 1), (1, 0), (1, 2)]) is None
    assert way([(0, 1), (1, 3), (3, 1), (1, 2)]) is None
    assert way([(0, 1)]) is None


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("side", [False, True])
def test_fits_are_proven(seed, side):
    moves = [*CHAIN, ("a", "d"), ("b", "d")] if side else CHAIN
    data = _spells(seed, 40, side, 40 if side else 0)
    model = ParametricMultiState.fit(
        **data, transitions=moves, dist=Exponential
    )
    if model.maximum == "no finite maximum":
        pytest.skip("best at an intensity of 0")
    assert model.maximum == "verified"
    assert 0 <= model.maximum_gap <= 1e-6
    restored = surpyval.from_dict(model.to_dict())
    assert restored.maximum_gap == model.maximum_gap
    # No other intensities are better
    rates = np.array([float(m.Hf(1.0)) for m in model._models()])
    lik = model._interval_likelihood()
    level = lik.neg_ll(model._models())
    rng = np.random.default_rng(seed)
    for _ in range(12):
        other = rates * np.exp(rng.normal(0, 0.4, rates.size))
        models = [Exponential.from_params([q]) for q in other]
        assert lik.neg_ll(models) >= level - model.maximum_gap - 1e-8
    assert (proof.gap_of(model._data, rates * 1.03) or 1.0) > 1e-6


def test_what_is_not_proven():
    data = _spells(3, 40)
    model = ParametricMultiState.fit(**data, transitions=CHAIN, dist=Weibull)
    assert model.maximum != "verified"
    assert model.maximum_gap is None
