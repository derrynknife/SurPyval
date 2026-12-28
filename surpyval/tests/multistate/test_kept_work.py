"""What a multi-state model keeps between bounds: the predictions at moved
parameters behind a standard error, and the refits of a seed. The bounds are
what they are without it."""

import pickle
import sys
import threading

import numpy as np
import pytest

import surpyval as sp
from surpyval import _bootstrap
from surpyval.multistate import (
    MultiStateProportionalHazards,
    ParametricMultiState,
    ParametricMultiStateRegression,
    parametric,
    regression,
)
from surpyval.utils.no_maximum import BootstrapRefitWarning

RNG = np.random.default_rng(2521)


def _spells():
    """40 units: well, ill, dead."""
    rows = []
    for i in range(40):
        z = float(i % 2)
        ill = 10 * RNG.weibull(1.5) * np.exp(-0.3 * z)
        dead, end = 14 * RNG.weibull(1.2), RNG.uniform(5, 20)
        first = min(ill, dead, end)
        to = "ill" if first == ill else "dead" if first == dead else None
        rows.append((0.0, first, "well", to, i, z))
        if to == "ill":
            last = first + 6 * RNG.weibull(1.1)
            rows.append(
                (first, min(last, end), "ill")
                + ("dead" if last < end else None, i, z)
            )
    tl, x, state, e, unit, z = zip(*rows)
    return dict(x=x, e=list(e), state=list(state), tl=tl, i=unit), z


SPELLS, Z = _spells()


def _plain(clock):
    return ParametricMultiState.fit(**SPELLS, dist=sp.Weibull, clock=clock)


def _regression(clock):
    return ParametricMultiStateRegression.fit(
        Z=np.array(Z)[:, None], **SPELLS, clock=clock
    )


def _all_wald(model):
    """Bounds of every kind, at two levels and from two starts."""
    row = () if type(model) is ParametricMultiState else ([1.0],)
    out = []
    for state in model.transitions.states:
        for name in ("cb", "length_of_stay_cb"):
            for alpha, start in ((0.05, None), (0.2, "well"), (0.2, "ill")):
                bound = getattr(model, name)(
                    [2.0, 7.0], *row, state, from_state=start, alpha_ci=alpha
                )
                out.append(np.ravel(bound))
    return np.concatenate(out)


@pytest.mark.parametrize("clock", ["forward", "reset"])
@pytest.mark.parametrize("fit", [_plain, _regression])
def test_the_moved_predictions_are_made_once(fit, clock, monkeypatch):
    model, alone = fit(clock), fit(clock)
    calls, matrices = [], type(model)._matrices

    def counted(self, models, *args):
        calls.append(models is not None)
        return matrices(self, models, *args)

    monkeypatch.setattr(type(model), "_matrices", counted)
    kept = _all_wald(model)
    made = sum(calls)
    size = model._estimates().size
    # (the probabilities and the times spent: two moves of each parameter)
    assert made <= 2 * (2 * size + 1)
    monkeypatch.setattr(parametric, "_KEPT_BYTES", 0)
    calls.clear()
    assert np.array_equal(kept, _all_wald(alone), equal_nan=True)
    assert sum(calls) > 5 * made
    assert "moved" not in alone._cache


def test_what_is_kept_is_of_the_last_queries():
    model = _plain("forward")
    for x in np.arange(1.0, 12.0):
        model.occupancy_se(x, "ill")
    assert len(model._cache["moved"]) == parametric._KEPT_QUERIES
    assert "moved" not in pickle.loads(pickle.dumps(model))._cache


def _cox():
    return MultiStateProportionalHazards.fit(Z=np.array(Z)[:, None], **SPELLS)


def _bootstrap_bounds(model, seed=1):
    ask = {"method": "bootstrap", "n_boot": 12, "random_state": seed}
    return np.concatenate(
        [
            np.ravel(model.cb(x, [1.0], state, from_state=start, **ask))
            for state in ("ill", "dead")
            for x, start in (([2.0, 7.0], None), ([4.0], "well"))
        ]
    )


@pytest.mark.filterwarnings("ignore")
def test_the_refits_of_a_seed_are_drawn_once(monkeypatch):
    drawn, draws = [], _bootstrap.bootstrap_draws

    def counted(*args, **kwargs):
        drawn.append(1)
        return draws(*args, **kwargs)

    monkeypatch.setattr(_bootstrap, "bootstrap_draws", counted)
    model = _cox()
    kept = _bootstrap_bounds(model)
    assert len(drawn) == 1
    assert np.array_equal(kept, _bootstrap_bounds(model))
    assert len(drawn) == 1
    # a stream of random numbers is drawn from each time, and is the seed's
    fresh = model.cb(
        [2.0, 7.0],
        [1.0],
        "ill",
        method="bootstrap",
        n_boot=12,
        random_state=np.random.default_rng(1),
    )
    assert len(drawn) == 2
    assert np.array_equal(kept[:4], np.ravel(fresh))
    for seed in range(2, 7):
        _bootstrap_bounds(model, seed)
    assert len(model._boot_refits) == regression._KEPT_SETS
    assert "_boot_refits" not in pickle.loads(pickle.dumps(model)).__dict__


@pytest.mark.filterwarnings("ignore")
def test_a_refit_without_the_value_is_left_out_and_counted(monkeypatch):
    """Where the value of a refit cannot be worked out, the refits are drawn
    with it, and that one is counted as failed."""
    model, seen = _cox(), []
    occupancy = MultiStateProportionalHazards.occupancy

    def failing(self, *args, **kwargs):
        if self is not model:
            seen.append(self)
            if len(seen) in (3, 6):
                raise ValueError("no value")
        return occupancy(self, *args, **kwargs)

    monkeypatch.setattr(MultiStateProportionalHazards, "occupancy", failing)
    with pytest.warns(
        BootstrapRefitWarning, match="1 of the 12.*1 raised ValueError"
    ):
        model.cb(
            4.0, [1.0], "ill", method="bootstrap", n_boot=12, random_state=1
        )


@pytest.mark.filterwarnings("ignore")
def test_what_the_refits_take_is_bounded(monkeypatch):
    """Nothing that a refit works out for a prediction stays with it, however
    many covariate rows are asked for, and a set over the limit is not
    kept."""
    ask = {"method": "bootstrap", "n_boot": 12, "random_state": 1}
    model = _cox()
    model.cb(4.0, [0.0], "ill", **ask)
    (fits,) = model._boot_refits.values()
    size = _bootstrap.array_bytes(fits.fits)
    for z in (0.5, 1.0, 1.5):
        model.cb(4.0, [z], "ill", **ask)
    assert _bootstrap.array_bytes(fits.fits) == size
    monkeypatch.setattr(regression, "_KEPT_BYTES", size - 1)
    other = _cox()
    bound = other.cb(4.0, [1.0], "ill", **ask)
    assert not other._boot_refits
    assert np.array_equal(bound, model.cb(4.0, [1.0], "ill", **ask))


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("change", ["Z", "x", "ties"])
def test_the_refits_of_what_has_changed_are_drawn_again(change):
    """The model holds the user's own arrays, which can be changed in place,
    and an option can be set by hand: the refits of before are not those of
    the model as it is."""
    spells = {**SPELLS, "x": np.array(SPELLS["x"])}
    # (moves at the same time, for the two ways with ties to differ)
    spells["x"] = np.ceil(spells["x"] * 2) / 2
    spells["tl"] = np.ceil(np.array(SPELLS["tl"]) * 2) / 2
    keep = spells["x"] > spells["tl"]
    spells = {k: np.array(v, dtype=object)[keep] for k, v in spells.items()}
    spells["x"] = spells["x"].astype(float)
    spells["tl"] = spells["tl"].astype(float)
    row = np.array(Z)[keep][:, None]

    def changed(asked_before):
        x, own = spells["x"].copy(), row.copy()
        model = MultiStateProportionalHazards.fit(**{**spells, "x": x}, Z=own)
        before = _bootstrap_bounds(model) if asked_before else None
        if change == "Z":
            own[:] = own * 2
        elif change == "x":
            x[:] = x + 0.25
        else:
            model.tie_method = "breslow"
        return before, _bootstrap_bounds(model)

    before, after = changed(True)
    assert np.array_equal(after, changed(False)[1], equal_nan=True)
    assert not np.array_equal(after, before, equal_nan=True)


@pytest.mark.filterwarnings("ignore")
def test_the_limit_is_of_all_the_sets_together(monkeypatch):
    model = _cox()
    _bootstrap_bounds(model, 1)
    (fits,) = model._boot_refits.values()
    size = _bootstrap.array_bytes(fits.fits)
    monkeypatch.setattr(regression, "_KEPT_BYTES", int(2.5 * size))
    for seed in range(2, 6):
        _bootstrap_bounds(model, seed)
        held = [one.fits for one in model._boot_refits.values()]
        assert _bootstrap.array_bytes(held) <= 2.5 * size
        # (the oldest go first)
        assert [key[1] for key in model._boot_refits][-1] == seed
    assert 1 <= len(model._boot_refits) <= 3


def test_threads_can_share_a_model():
    model, wrong = _plain("forward"), []

    def ask(start):
        try:
            for k in range(start, start + 10_000):
                own = model._kept_moved((k % 40,), 1)
                if own.setdefault("of", k % 40) != k % 40:
                    wrong.append(k)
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
    assert len(model._cache["moved"]) <= parametric._KEPT_QUERIES
