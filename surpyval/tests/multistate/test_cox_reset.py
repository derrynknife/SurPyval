"""The Cox model per transition on the reset clock
(``MultiStateProportionalHazards(clock="reset")``): a semi-Markov model
whose hazards are step functions of the time in a state, and its state
occupation probabilities, which are exact sums."""

import json
import pickle
from functools import lru_cache

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from surpyval import CoxPH, SurpyvalData
from surpyval.multistate import (
    MultiStateProportionalHazards,
    ParametricMultiStateRegression,
    _stepmarkov,
)
from surpyval.utils.no_maximum import BootstrapRefitWarning

from .test_semimarkov import ID, ID_PARAMS, REC, REC_PARAMS, STATES, _simulate

EFFECT = {pair: 0.5 for pair in REC_PARAMS}
# Where few are left in a state the predicted hazards of leaving it can
# add up to more than 1: the model warns, and the tests below take the
# same rule (every unit left leaves, by the hazards' shares).
OVER = "ignore:For the covariates"


def _data(params, n, cens, seed, decimals=None):
    Z = np.random.default_rng(seed + 100).integers(0, 2, n)
    d = _simulate(n, params, cens, seed, Z=Z, effect=EFFECT)
    if decimals is not None:
        # Each stay recorded to a resolution (rounded up, so none has no
        # length), a unit's rows following on from one another.
        ticks = np.ceil((d["x"] - d["tl"]) * 10**decimals)
        end = np.zeros(ticks.size)
        for k in range(ticks.size):
            first = k == 0 or d["i"][k] != d["i"][k - 1]
            end[k] = ticks[k] + (0.0 if first else end[k - 1])
        d["tl"] = (end - ticks) / 10**decimals
        d["x"] = end / 10**decimals
    return d


def _fit(d, tm, **kwargs):
    return MultiStateProportionalHazards.fit(
        d["x"],
        d["Z"],
        d["e"],
        d["state"],
        tl=d["tl"],
        i=d["i"],
        transitions=tm,
        clock="reset",
        **kwargs,
    )


@pytest.fixture(scope="module")
def id_data():
    return _data(ID_PARAMS, 300, 30.0, 11)


@pytest.fixture(scope="module")
def id_model(id_data):
    return _fit(id_data, ID)


@pytest.fixture(scope="module")
def rec_data():
    # recorded to one decimal place, so the entry times fall on a grid
    return _data(REC_PARAMS, 150, 20.0, 12, decimals=1)


@pytest.fixture(scope="module")
def rec_model(rec_data):
    return _fit(rec_data, REC)


def _steps(model, z):
    """Each transition's hazard increments at the model's durations, read
    from its public cumulative hazard; those out of one state scaled to
    add up to at most 1."""
    out = {}
    for a, b in model.transitions.transitions:
        H = model.cumulative_hazard(model.t, np.atleast_2d(z), a, b)
        out[a, b] = np.diff(H, prepend=0.0)
    for state in model.states:
        pairs = [p for p in out if p[0] == state]
        if pairs:
            total = sum(out[p] for p in pairs)
            for p in pairs:
                out[p] = out[p] / np.maximum(total, 1.0)
    return out


# ---------------------------------------------------------------------------
# The fit
# ---------------------------------------------------------------------------
def test_each_transition_is_a_cox_model_of_the_time_in_its_state(id_data):
    model = _fit(id_data, ID)
    d = id_data
    dur = d["x"] - d["tl"]
    for h, (a, b) in enumerate(ID.transitions):
        rows = d["state"] == a
        c = np.where(d["e"][rows] == b, 0, 1)
        cox = CoxPH.fit(dur[rows], d["Z"][rows], c)
        assert_allclose(model.betas[h], cox.beta, rtol=1e-6)
    assert model.clock == "reset"
    assert "Clock: reset" in repr(model)
    assert_allclose(
        model.t, np.unique(dur[np.array([e is not None for e in d["e"]])])
    )


def test_the_forward_clock_is_unchanged_and_the_default(id_data):
    d = id_data
    args = (d["x"], d["Z"], d["e"], d["state"])
    kw = dict(tl=d["tl"], i=d["i"], transitions=ID)
    default = MultiStateProportionalHazards.fit(*args, **kw)
    forward = MultiStateProportionalHazards.fit(*args, clock="forward", **kw)
    assert default.clock == "forward"
    assert "Clock" not in repr(default)
    assert "clock" not in default.to_dict()
    assert_allclose(default.params, forward.params, rtol=0, atol=0)


@pytest.mark.filterwarnings(OVER)
def test_recovers_the_effects_and_agrees_with_the_parametric_model():
    d = _data(REC_PARAMS, 1500, 20.0, 13, decimals=2)
    model = _fit(d, REC)
    se = model.standard_errors()
    assert np.all(np.abs(model.params - 0.5) < 3.5 * se)
    from surpyval import WeibullPH

    par = ParametricMultiStateRegression.fit(
        d["x"],
        d["Z"],
        d["e"],
        d["state"],
        tl=d["tl"],
        i=d["i"],
        transitions=REC,
        model=WeibullPH,
        clock="reset",
    )
    x = np.array([2.0, 5.0, 10.0])
    for state in STATES:
        cox = model.occupancy(x, [1.0], state, from_state="healthy")
        ref = par.occupancy(x, [1.0], state, from_state="healthy")
        assert_allclose(cox, ref, atol=0.03)


# ---------------------------------------------------------------------------
# The probabilities
# ---------------------------------------------------------------------------
@pytest.mark.filterwarnings(OVER)
def test_illness_death_is_the_sum_over_the_times_ill_is_entered(id_model):
    z = [1.0]
    inc = _steps(id_model, z)
    u = id_model.t
    leave = inc["healthy", "ill"] + inc["healthy", "dead"]
    before = np.concatenate([[1.0], np.cumprod(1 - leave)[:-1]])

    def stay_ill(v):
        return np.prod(1 - inc["ill", "dead"][u <= v])

    for t in (0.0, 3.0, 8.0, 15.0, 40.0):
        healthy = np.prod(1 - leave[u <= t])
        on = (u <= t) & (inc["healthy", "ill"] > 0)
        ill = sum(
            before[j] * inc["healthy", "ill"][j] * stay_ill(t - u[j])
            for j in np.flatnonzero(on)
        )
        got = [
            id_model.occupancy(t, z, s, from_state="healthy") for s in STATES
        ]
        assert_allclose(got, [healthy, ill, 1 - healthy - ill], atol=1e-13)


@pytest.mark.filterwarnings(OVER)
def test_a_way_back_is_the_renewal_recursion(rec_model):
    """Against the renewal equation written as a recursion over single
    moves, on the grid of the times (one decimal place)."""
    z = [0.0]
    inc = _steps(rec_model, z)
    u = np.rint(rec_model.t * 10).astype(int)
    idx = {s: k for k, s in enumerate(STATES)}
    moves, stay = {}, {}
    for s in STATES:
        out = [pair for pair in inc if pair[0] == s]
        leave = sum((inc[p] for p in out), np.zeros(u.size))
        after = np.cumprod(1 - leave)
        stay[s] = after
        before = np.concatenate([[1.0], after[:-1]])
        moves[s] = [(p[1], before * inc[p]) for p in out]

    @lru_cache(maxsize=None)
    def occ(state, tau):
        out = np.zeros(3)
        j = np.searchsorted(u, tau, side="right")
        out[idx[state]] = stay[state][j - 1] if j else 1.0
        for to, mass in moves[state]:
            for i in range(j):
                if mass[i] > 0:
                    out = out + mass[i] * occ(to, tau - int(u[i]))
        return out

    for t in (0.5, 1.0, 2.5):
        want = occ("healthy", int(round(t * 10)))
        got = [
            rec_model.occupancy(t, z, s, from_state="healthy") for s in STATES
        ]
        assert_allclose(got, want, atol=1e-12)
        assert_allclose(sum(got), 1.0, atol=1e-12)


@pytest.mark.filterwarnings(OVER)
def test_a_way_back_is_the_simulation_of_its_paths(rec_model):
    """Against paths simulated from the step hazards (R mstate's
    ``mssample``, written out here), to its Monte Carlo error."""
    z = [1.0]
    inc = _steps(rec_model, z)
    u = rec_model.t
    rng = np.random.default_rng(5)
    table = {}
    for s in STATES:
        out = [pair for pair in inc if pair[0] == s]
        if not out:
            continue
        leave = sum((inc[p] for p in out), np.zeros(u.size))
        before = np.concatenate([[1.0], np.cumprod(1 - leave)[:-1]])
        mass = np.array([before * inc[p] for p in out])
        table[s] = ([p[1] for p in out], mass)
    horizon, n = 6.0, 20000
    at = np.array([1.0, 3.0, 6.0])
    counts = np.zeros((at.size, 3))
    for _ in range(n):
        t, state, path = 0.0, "healthy", [(0.0, "healthy")]
        while state in table and t <= horizon:
            to, mass = table[state]
            flat = mass.ravel()
            stays = max(1.0 - flat.sum(), 0.0)
            chances = np.append(flat, stays)
            k = rng.choice(flat.size + 1, p=chances / chances.sum())
            if k == flat.size:
                break
            t += u[k % u.size]
            state = to[k // u.size]
            path.append((t, state))
        times = np.array([p[0] for p in path])
        for q, when in enumerate(at):
            last = np.searchsorted(times, when, side="right") - 1
            counts[q, STATES.index(path[last][1])] += 1
    want = counts / n
    got = rec_model.transition_probabilities(at, z)[:, 0, :]
    se = np.sqrt(want * (1 - want) / n)
    assert np.all(np.abs(got - want) < 4 * se + 1e-4)


@pytest.mark.filterwarnings(OVER)
def test_probabilities_are_proper(rec_model):
    x = np.array([0.0, 0.3, 1.0, 4.0, 9.0, 30.0])
    P = rec_model.transition_probabilities(x, [1.0])
    assert P.shape == (6, 3, 3)
    assert_allclose(P[0], np.eye(3), atol=0)
    assert_allclose(P.sum(axis=-1), 1.0, atol=1e-12)
    assert np.all(P >= 0)
    # "dead" absorbs: its probability never falls
    assert np.all(np.diff(P[:, 0, 2]) >= -1e-14)


@pytest.mark.filterwarnings(OVER)
def test_a_prediction_does_not_depend_on_the_other_times(rec_model):
    x = np.array([0.7, 2.0, 5.5])
    together = rec_model.occupancy(x, [1.0], "ill", from_state="healthy")
    for k, t in enumerate(x):
        alone = rec_model.occupancy(t, [1.0], "ill", from_state="healthy")
        assert_allclose(alone, together[k], rtol=1e-12)
    far = rec_model.occupancy(
        np.append(x, 200.0), [1.0], "ill", from_state="healthy"
    )
    assert_allclose(far[:3], together, rtol=1e-10)


@pytest.mark.filterwarnings(OVER)
def test_a_later_start_shifts_the_clock(id_model):
    x = np.array([2.0, 6.0])
    a = id_model.occupancy(x, [0.0], "dead", from_state="ill")
    b = id_model.occupancy(x + 5.0, [0.0], "dead", s=5.0, from_state="ill")
    assert_allclose(a, b, rtol=1e-12)
    before = id_model.occupancy(4.0, [0.0], "dead", s=5.0, from_state="ill")
    assert np.isnan(before)


@pytest.mark.filterwarnings(OVER)
@pytest.mark.parametrize("k", [3.0, 24.0, 1e-3, 1 / 7, 1 / 365.25])
def test_time_units_do_not_matter(rec_data, k):
    """Times in another unit (tenths of a week as days, days as years)
    tie the same stays, fall on the same grid and give the same model:
    neither the ties nor the grid are read from the decimal places."""
    d = rec_data
    grid = _fit(d, REC)
    scaled = _fit(dict(d, x=d["x"] * k, tl=d["tl"] * k), REC)
    assert grid._process(np.array([1.0])).step == pytest.approx(0.1)
    step = scaled._process(np.array([1.0])).step
    assert step == pytest.approx(0.1 * k, rel=1e-9)
    assert scaled.t.size == grid.t.size
    assert_allclose(scaled.params, grid.params, rtol=1e-8)
    x = np.array([0.55, 1.25, 6.0])
    for state in STATES:
        assert_allclose(
            scaled.occupancy(x * k, [1.0], state, from_state="healthy"),
            grid.occupancy(x, [1.0], state, from_state="healthy"),
            atol=1e-9,
        )


@pytest.mark.filterwarnings(OVER)
def test_times_with_no_common_resolution_give_the_same(rec_data, monkeypatch):
    """Entry times kept as they are (no grid to put them on) give the
    probabilities of the gridded ones."""
    grid = _fit(rec_data, REC)
    free = _fit(rec_data, REC)
    monkeypatch.setattr(_stepmarkov, "resolution", lambda t: None)
    assert free._process(np.array([1.0])).step is None
    x = np.array([0.55, 1.25])
    for state in STATES:
        assert_allclose(
            free.occupancy(x, [1.0], state, from_state="healthy"),
            grid.occupancy(x, [1.0], state, from_state="healthy"),
            atol=1e-10,
        )


def test_stays_of_one_recorded_length_are_tied():
    """6.9 - 2.3 and 4.6 differ in their last digit; both are one stay
    of 4.6, in any unit. Times that differ by more than rounding are
    not tied, however close, and none is moved to 0."""
    assert 6.9 - 2.3 != 4.6
    for k in (1.0, 1 / 7, 1 / 365.25, 1e6):
        got = _stepmarkov.snapped(k * np.array([6.9 - 2.3, 4.6, 1.2]))
        assert got[0] == got[1] != got[2]
        assert_allclose(got, k * np.array([4.6, 4.6, 1.2]), rtol=1e-15)
    apart = np.array([1.0, 1.0000004, 3e-7, 2.0, 5.0])
    assert_allclose(_stepmarkov.snapped(apart), apart, rtol=0, atol=0)
    free = np.array([np.pi, 1.0])
    assert_allclose(_stepmarkov.snapped(free), free, rtol=0, atol=0)


@pytest.mark.filterwarnings(OVER)
def test_a_very_short_stay_is_kept():
    """A stay of 3e-7 among stays of whole units is a stay, not a tie
    with 0: at the start of a prediction a unit is in the state it has
    just entered."""
    x = [2.0, 2.0000003, 3.0, 5.0, 1.0, 4.0, 6.0, 2.0, 7.0]
    tl = [0.0, 2.0, 0.0, 3.0, 0.0, 1.0, 0.0, 0.0, 2.0]
    state = ["healthy", "ill", "healthy", "ill", "healthy", "ill",
             "healthy", "healthy", "ill"]  # fmt: skip
    e = ["ill", "dead", "ill", "dead", "ill", "dead", "dead", "ill", None]
    i = [1, 1, 2, 2, 3, 3, 4, 5, 5]
    Z = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0])[:, None]
    model = MultiStateProportionalHazards.fit(
        x, Z, e, state, tl=tl, i=i, transitions=ID, clock="reset",
        shared=[0],
    )  # fmt: skip
    assert model.t.min() == pytest.approx(3e-7, rel=1e-6)
    P = model.transition_probabilities([0.0, 1e-7], [0.0])
    assert_allclose(P[0], np.eye(3), atol=0)
    assert_allclose(P[1], np.eye(3), atol=0)


def test_resolution():
    assert _stepmarkov.resolution(np.array([3.0, 12.0, 30.0])) == 3.0
    assert _stepmarkov.resolution(np.array([0.25, 1.5, 2.0])) == pytest.approx(
        0.25
    )
    # the same grid in another unit
    days = np.array([0.3, 1.1, 4.6, 12.0])
    for k in (1 / 7, 1 / 365.25, 24.0, 1e-3, 1e4):
        assert _stepmarkov.resolution(days * k) == pytest.approx(
            0.1 * k, rel=1e-9
        )
    assert _stepmarkov.resolution(np.array([np.pi, 1.0])) is None
    assert _stepmarkov.resolution(np.array([])) is None
    rng = np.random.default_rng(3)
    assert _stepmarkov.resolution(rng.uniform(1, 9, 50)) is None


# ---------------------------------------------------------------------------
# Bounds
# ---------------------------------------------------------------------------
@pytest.mark.filterwarnings(OVER)
def test_bootstrap_bounds(id_model):
    x = np.array([3.0, 10.0])
    kw = dict(from_state="healthy", method="bootstrap", n_boot=40)
    a = id_model.cb(x, [1.0], "ill", random_state=3, **kw)
    b = id_model.cb(x, [1.0], "ill", random_state=3, **kw)
    assert_allclose(a, b, rtol=0, atol=0)
    p = id_model.occupancy(x, [1.0], "ill", from_state="healthy")
    assert a.shape == (2, 2)
    assert np.all(a[:, 0] < p) and np.all(p < a[:, 1])
    lower = id_model.cb(x, [1.0], "ill", random_state=3, bound="lower", **kw)
    wide = id_model.cb(x, [1.0], "ill", random_state=3, alpha_ci=0.1, **kw)
    assert lower.shape == (2,)
    assert_allclose(lower, wide[:, 0], rtol=0, atol=0)
    # past the longest time a unit was followed for: no bound
    with pytest.warns(UserWarning, match="past"):
        past = id_model.cb(1e3, [1.0], "ill", random_state=3, **kw)
    assert np.all(np.isnan(past))


def test_method_none_is_the_default_which_the_reset_clock_refuses(id_model):
    # None is the default, "wald", refused on the reset clock as when
    # method is left out: never a bootstrap the caller did not ask for.
    kw = dict(from_state="healthy", n_boot=5, random_state=0)
    for method in (None, "wald", "WALD"):
        with pytest.raises(ValueError) as refused:
            id_model.cb(3.0, [1.0], "ill", method=method, **kw)
        message = str(refused.value)
        assert "no Wald bound" in message and "method='bootstrap'" in message
    with pytest.raises(ValueError) as left_out:
        id_model.cb(3.0, [1.0], "ill", **kw)
    with pytest.raises(ValueError) as none:
        id_model.cb(3.0, [1.0], "ill", method=None, **kw)
    assert str(none.value) == str(left_out.value)
    # the bootstrap, asked for in any case
    np.testing.assert_array_equal(
        id_model.cb(3.0, [1.0], "ill", method="Bootstrap", **kw),
        id_model.cb(3.0, [1.0], "ill", method="bootstrap", **kw),
    )


@pytest.mark.filterwarnings(OVER)
def test_bootstrap_bounds_on_the_forward_clock_are_near_the_wald(id_data):
    d = id_data
    model = MultiStateProportionalHazards.fit(
        d["x"], d["Z"], d["e"], d["state"], tl=d["tl"], i=d["i"],
        transitions=ID,
    )  # fmt: skip
    args = (np.array([10.0]), [1.0], "dead")
    wald = model.cb(*args, from_state="healthy")
    boot = model.cb(
        *args,
        from_state="healthy",
        method="bootstrap",
        n_boot=200,
        random_state=8,
    )
    assert_allclose(boot, wald, atol=0.03)


@pytest.mark.filterwarnings(OVER)
def test_a_resample_without_a_transition_is_left_out_with_a_warning(id_data):
    """With two units moving straight from healthy to dead, about one
    resample in seven has neither, and cannot be fitted."""
    d = id_data
    direct = (d["state"] == "healthy") & (d["e"] == "dead")
    drop = np.isin(d["i"], np.unique(d["i"][direct])[2:])
    few = {k: v[~drop] for k, v in d.items()}
    model = _fit(few, ID, shared=[0])
    with pytest.warns(BootstrapRefitWarning, match="of the 60"):
        out = model.cb(
            2.0,
            [0.0],
            "ill",
            from_state="healthy",
            method="bootstrap",
            n_boot=60,
            random_state=1,
        )
    assert out.shape == (2,)
    assert np.all(np.isfinite(out))


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------
@pytest.mark.filterwarnings(OVER)
def test_refusals(id_model, id_data, monkeypatch):
    d = id_data
    with pytest.raises(ValueError, match="clock"):
        MultiStateProportionalHazards.fit(
            d["x"], d["Z"], d["e"], d["state"], tl=d["tl"], clock="backward"
        )
    with pytest.raises(ValueError, match="method='bootstrap'"):
        id_model.occupancy_se(3.0, [1.0], "ill", from_state="healthy")
    with pytest.raises(ValueError, match="method='bootstrap'"):
        id_model.cb(3.0, [1.0], "ill", from_state="healthy")
    with pytest.raises(ValueError, match="likelihood-ratio"):
        id_model.cb(3.0, [1.0], "ill", from_state="healthy", method="lr")
    with pytest.raises(ValueError, match="method"):
        id_model.cb(3.0, [1.0], "ill", from_state="healthy", method="exact")
    with pytest.raises(ValueError, match="from_state"):
        id_model.occupancy(8.0, [1.0], "ill", s=5.0)
    # a spell observed from the start of the clock that ends before it
    with pytest.raises(ValueError, match="x - tl"):
        MultiStateProportionalHazards.fit(
            [-2.0, 3.0, 4.0],
            [[0.0], [0.0], [1.0]],
            ["ill", "dead", "dead"],
            ["healthy", "ill", "healthy"],
            tl=[-np.inf, -2.0, -np.inf],
            i=[1, 1, 2],
            transitions=ID,
            clock="reset",
        )
    monkeypatch.setattr(_stepmarkov, "MAX_WORK", 50)
    fresh = _fit(d, ID)
    with pytest.raises(ValueError, match="common resolution"):
        fresh.occupancy(10.0, [1.0], "dead", from_state="healthy")


@pytest.mark.filterwarnings(OVER)
def test_times_off_a_grid_with_a_way_back_are_refused_saying_so():
    """Simulated times share no resolution, and with a way back the
    times a state is entered at multiply with every move: even an early
    prediction is refused, saying that the model needs times on a grid.
    Only the entry times up to the time asked for are counted, so a
    very early one is still worked out."""
    model = _fit(_data(REC_PARAMS, 150, 20.0, 12), REC)
    assert model._process(np.array([1.0])).step is None
    with pytest.raises(ValueError, match="needs times on a grid"):
        model.occupancy(1.0, [1.0], "ill", from_state="healthy")
    early = [
        model.occupancy(0.05, [1.0], s, from_state="healthy") for s in STATES
    ]
    assert_allclose(sum(early), 1.0, atol=1e-12)


# ---------------------------------------------------------------------------
# Entry points and saving
# ---------------------------------------------------------------------------
@pytest.mark.filterwarnings(OVER)
def test_entry_points_agree(rec_data, rec_model):
    d = rec_data
    df = pd.DataFrame(
        {
            "x": d["x"],
            "z": d["Z"][:, 0],
            "e": d["e"],
            "state": d["state"],
            "tl": d["tl"],
            "i": d["i"],
        }
    )
    from_df = MultiStateProportionalHazards.fit_from_df(
        df, "x", ["z"], "e", "state", tl_col="tl", i_col="i",
        transitions=REC, clock="reset",
    )  # fmt: skip
    data = SurpyvalData(
        x=d["x"], Z=d["Z"], e=d["e"], s=d["state"], tl=d["tl"], i=d["i"]
    )
    from_data = MultiStateProportionalHazards.fit(
        data, transitions=REC, clock="reset"
    )
    x = np.array([1.0, 4.0])
    want = rec_model.occupancy(x, [1.0], "ill", from_state="healthy")
    for other in (from_df, from_data):
        assert other.clock == "reset"
        assert_allclose(other.params, rec_model.params, rtol=1e-12)
        assert_allclose(
            other.occupancy(x, [1.0], "ill", from_state="healthy"),
            want,
            rtol=1e-12,
        )


@pytest.mark.filterwarnings(OVER)
def test_round_trips(rec_model):
    x = np.array([1.0, 4.0])
    want = rec_model.transition_probabilities(x, [1.0])
    d = json.loads(json.dumps(rec_model.to_dict()))
    assert d["clock"] == "reset"
    for other in (
        MultiStateProportionalHazards.from_dict(d),
        pickle.loads(pickle.dumps(rec_model)),
    ):
        assert other.clock == "reset"
        assert_allclose(
            other.transition_probabilities(x, [1.0]), want, rtol=0, atol=0
        )
