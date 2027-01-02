"""The discrete-time models keep the refits of their bootstrap for a whole
number as the seed: bounds on other values, or at other levels, take them
again, and are what they would be with refits of their own."""

import pickle
import sys
import threading
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval import _bootstrap
from surpyval.multistate import DiscreteTimeMultiState
from surpyval.univariate import discrete_time_regression as module

X = [3, 5, 2, 8, 4, 6, 1, 7, 3, 9, 5, 2, 4, 6]
Z = [1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1]
E = ["a", "b", "a", None, "b", "a", "b", None, "a", None, "a", "b", "a", "b"]


def _one():
    c = [int(e is None) for e in E]
    return sp.DiscreteTimeRegression.fit(X, Z, c, baseline="constant")


def _causes():
    return sp.DiscreteTimeCompetingRisks.fit(X, Z, E, baseline="constant")


def _states():
    return DiscreteTimeMultiState.fit(
        x=[2, 6, 3, 4, 5, 7, 6],
        Z=None,
        e=["ill", "dead", "ill", None, "dead", None, "dead"],
        state=["healthy", "ill", "healthy", "ill"] + ["healthy"] * 3,
        tl=[0, 2, 0, 3, 0, 0, 0],
        i=[1, 1, 2, 2, 3, 4, 5],
        baseline="constant",
    )


MODELS = {"one": _one, "causes": _causes, "states": _states}


def _bounds(model, seed=1, method="bootstrap", **options):
    """Bounds of several kinds: on two parameters, and on a function."""
    ask = {"method": method, "n_boot": 12, "random_state": seed, **options}
    names = model.parameter_names
    out = [model.param_cb(names[k], **ask) for k in (0, -1)]
    if isinstance(model, DiscreteTimeMultiState):
        out.append(model.cb([4], None, "ill", **ask))
    else:
        event = {"event": "a", "on": "cif"} if len(names) > 2 else {}
        out.append(model.cb([4], [1], **event, **ask))
    return np.concatenate([np.ravel(v) for v in out])


@pytest.fixture
def drawn(monkeypatch):
    """The number of resamples drawn, call by call."""
    calls, draws = [], _bootstrap.bootstrap_draws

    def counted(rs, g, n_boot, *args, **kwargs):
        calls.append(n_boot)
        return draws(rs, g, n_boot, *args, **kwargs)

    monkeypatch.setattr(_bootstrap, "bootstrap_draws", counted)
    return calls


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", MODELS)
def test_one_seed_is_one_set_of_refits(name, drawn):
    model = MODELS[name]()
    first = _bounds(model)
    # (one set for the coefficients, of a multi-state model one for each
    # state, whose two are asked for, and one for the values of the curve)
    sets = 3 if name == "states" else 2
    assert len(drawn) == sets
    again = _bounds(model)
    _bounds(model, alpha_ci=0.2, bound="lower")
    assert len(drawn) == sets
    assert np.array_equal(first, again, equal_nan=True)
    _bounds(model, seed=2)
    assert len(drawn) == 2 * sets


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", MODELS)
def test_no_seed_draws_afresh(name, drawn):
    model = MODELS[name]()
    _bounds(model, seed=None)
    _bounds(model, seed=np.random.default_rng(1))
    assert len(drawn) == 6
    assert not model.__dict__.get("_boot_refits")


@pytest.mark.parametrize("method", ["bootstrap", "bca"])
@pytest.mark.parametrize("name", MODELS)
def test_kept_refits_change_no_bound_and_no_warning(name, method, monkeypatch):
    def all_of(model):
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            values = [_bounds(model, method=method) for _ in range(2)]
        return values, [str(w.message) for w in said]

    kept, said = all_of(MODELS[name]())
    monkeypatch.setattr(module, "_KEPT_BYTES", 0)
    model = MODELS[name]()
    alone, warned = all_of(model)
    assert not model.__dict__["_boot_refits"]
    assert np.array_equal(kept, alone, equal_nan=True)
    assert said == warned


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", MODELS)
def test_what_is_kept_is_bounded_and_does_not_pickle(name):
    model = MODELS[name]()
    for seed in range(5):
        _bounds(model, seed=seed)
    assert len(model._boot_refits) == module._KEPT_SETS
    back = pickle.loads(pickle.dumps(model))
    assert "_boot_refits" not in back.__dict__
    assert np.array_equal(_bounds(back), _bounds(model), equal_nan=True)


def test_threads_can_share_a_model():
    """Eight threads that ask one model for the refits of many seeds, and are
    switched between as often as can be: each gets its own seed's."""
    model, wrong = _one(), []

    def ask(start):
        try:
            for k in range(start, start + 10_000):
                key = (k % 40,)
                found = model._kept_refits(key, 1, lambda: [key])
                if found != [key]:
                    wrong.append((key, found))
        except (KeyError, RuntimeError) as err:
            wrong.append(repr(err))

    every = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        threads = [
            threading.Thread(target=ask, args=(7 * k,)) for k in range(8)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        sys.setswitchinterval(every)
    assert not wrong
    assert len(model._boot_refits) <= module._KEPT_SETS
