"""``MultiState.cb(method='bootstrap')`` (#1637): the case bootstrap of the
Aalen-Johansen estimate, a unit drawn with all of its spells.

The refits are checked by hand against the public ``fit`` of the units
each resample draws, on the same stream of random numbers; the ideal
bootstrap against R's ``survfit`` is in
``surpyval/tests/reference/test_aj_bootstrap.py``.
"""

import numpy as np
import pytest

from surpyval.multistate import MultiState, TransitionMatrix
from surpyval.utils.linalg import bootstrap_quantile

SPELLS = dict(
    x=[2, 6, 3, 8, 4, 7, 9, 5, 10, 1, 4],
    e=[
        "ill",
        "dead",
        "ill",
        None,
        "dead",
        None,
        None,
        "ill",
        "dead",
        "ill",
        None,
    ],
    state=[
        "healthy",
        "ill",
        "healthy",
        "ill",
        "healthy",
        "healthy",
        "healthy",
        "healthy",
        "ill",
        "healthy",
        "ill",
    ],
    tl=[0, 2, 0, 3, 0, 0, 0, 0, 5, 0, 1],
    i=[1, 1, 2, 2, 3, 4, 5, 6, 6, 7, 7],
)
TM = TransitionMatrix.illness_death()
Q = np.array([1.5, 4.5, 6.5, 9.5])


def _percentile(draws, alpha_ci=0.05):
    return np.stack(
        [
            bootstrap_quantile(draws, alpha_ci / 2, nan_skip=True),
            bootstrap_quantile(draws, 1 - alpha_ci / 2, nan_skip=True),
        ],
        axis=-1,
    )


def _hand_draws(model, spells, state, seed, n_boot, from_state=None):
    """The engine's resamples on the same stream: each draws the units by
    subject; each refitted by the public ``fit`` of the drawn units'
    spells, every copy a unit of its own."""
    rs = model._resampling()
    rng = np.random.default_rng(seed)
    ids = np.asarray(spells["i"])
    subjects = np.unique(ids)
    out = []
    for _ in range(n_boot):
        drawn = rs.draw(rng).drawn
        rows, new_id = [], []
        for copy, unit in enumerate(drawn):
            here = np.flatnonzero(ids == subjects[unit])
            rows.extend(here)
            new_id.extend([copy] * here.size)
        rows = np.asarray(rows)
        refit = MultiState.fit(
            x=np.asarray(spells["x"], float)[rows],
            e=np.asarray(spells["e"], dtype=object)[rows],
            state=np.asarray(spells["state"], dtype=object)[rows],
            tl=np.asarray(spells["tl"], float)[rows],
            i=new_id,
            transitions=TM,
        )
        value = refit.occupancy(Q, state, from_state=from_state)
        # Past its last time a refit is settled only where everyone seen
        # then died.
        at_last = np.asarray(refit._data.x) == refit.last
        dead = TM.index("dead")
        if np.all(np.asarray(refit._data.h)[at_last] == dead):
            out.append(value)
        else:
            out.append(np.where(Q > refit.last, np.nan, value))
    return np.array(out)


@pytest.mark.parametrize("state", ["ill", "dead", "healthy"])
def test_bootstrap_is_the_hand_refits_percentiles(state):
    model = MultiState.fit(**SPELLS, transitions=TM)
    draws = _hand_draws(model, SPELLS, state, seed=3, n_boot=60)
    got = model.cb(Q, state, method="bootstrap", n_boot=60, random_state=3)
    np.testing.assert_allclose(got, _percentile(draws), rtol=1e-13)


def test_from_state_is_passed_to_the_refits():
    model = MultiState.fit(**SPELLS, transitions=TM)
    draws = _hand_draws(
        model, SPELLS, "dead", seed=4, n_boot=40, from_state="ill"
    )
    got = model.cb(
        Q,
        "dead",
        from_state="ill",
        method="bootstrap",
        n_boot=40,
        random_state=4,
    )
    np.testing.assert_allclose(got, _percentile(draws), rtol=1e-13)


def test_the_unit_is_the_subject_not_the_row():
    # Subject 1's two spells always come together: in every resample the
    # count of its first spell's row equals that of its second.
    model = MultiState.fit(**SPELLS, transitions=TM)
    rs = model._resampling()
    rng = np.random.default_rng(0)
    for _ in range(50):
        r = rs.draw(rng)
        assert r.counts[0] == r.counts[1]
        assert r.counts[2] == r.counts[3]


def test_a_row_of_count_two_is_two_units():
    # Without ids a row of count n is n units, so the resample of a
    # count-2 row has 0, 1, 2 or more copies, drawn as two units.
    spells = dict(
        x=[2, 3, 4],
        e=["ill", None, "ill"],
        state=["healthy", "healthy", "healthy"],
        n=[2, 1, 1],
    )
    model = MultiState.fit(**spells)
    twice = MultiState.fit(
        x=[2, 2, 3, 4],
        e=["ill", "ill", None, "ill"],
        state=["healthy"] * 4,
    )
    kw = dict(method="bootstrap", n_boot=50, random_state=6)
    # Units drawn one by one: the same units, so the same draws.
    np.testing.assert_array_equal(
        model.cb([2.5, 3.5], "ill", **kw), twice.cb([2.5, 3.5], "ill", **kw)
    )


def test_one_sided_and_past_the_last_time():
    model = MultiState.fit(**SPELLS, transitions=TM)
    kw = dict(method="bootstrap", n_boot=40, random_state=1)
    two = model.cb(Q, "ill", alpha_ci=0.2, **kw)
    np.testing.assert_array_equal(
        model.cb(Q, "ill", alpha_ci=0.1, bound="lower", **kw), two[:, 0]
    )
    with pytest.warns(UserWarning, match="past"):
        out = model.cb([11.0], "ill", **kw)
    assert np.all(np.isnan(out))


def test_no_transition_in_the_data_keeps_the_start():
    # (fixed with the bootstrap: such a resample raised IndexError)
    model = MultiState.fit(
        x=[1, 2], e=[None, None], state=["a", "a"], transitions=[("a", "b")]
    )
    np.testing.assert_array_equal(model.occupancy([0.5, 1.5], "a"), [1, 1])


def test_bootstrap_options_without_the_bootstrap_are_refused():
    model = MultiState.fit(**SPELLS, transitions=TM)
    with pytest.raises(ValueError, match="n_boot is for method='bootstrap'"):
        model.cb(Q, "ill", n_boot=7)


def test_lr_is_refused():
    model = MultiState.fit(**SPELLS, transitions=TM)
    with pytest.raises(ValueError, match="no likelihood-ratio bound"):
        model.cb(Q, "ill", method="lr")
    with pytest.raises(ValueError, match="'n_boot' must be"):
        model.cb(Q, "ill", method="bootstrap", n_boot=1)


def test_a_time_more_than_half_the_refits_miss_is_refused(monkeypatch):
    # The engine's past-half rule (#1752), on resamples given, not drawn:
    # 4 of 7 leave out the subject seen last, so end before the last
    # query time, more than half: its bound is refused (nan). The earlier
    # times keep the hand refits' percentiles.
    from surpyval.tests._helpers import script_resamples, without

    model = MultiState.fit(**SPELLS, transitions=TM)
    subjects = np.unique(SPELLS["i"])
    last = np.asarray(SPELLS["i"])[np.argmax(SPELLS["x"])]
    unit = int(np.flatnonzero(subjects == last)[0])
    resamples = without(unit, subjects.size, n_with=3, n_without=4)
    script_resamples(monkeypatch, resamples)
    draws = _hand_draws(model, SPELLS, "ill", seed=0, n_boot=7)
    np.testing.assert_array_equal(np.isnan(draws).sum(axis=0), [0, 0, 0, 4])
    script_resamples(monkeypatch, resamples)
    with pytest.warns(UserWarning, match="4 of 7"):
        got = model.cb(Q, "ill", method="bootstrap", n_boot=7, random_state=0)
    assert np.all(np.isnan(got[3]))
    np.testing.assert_allclose(got[:3], _percentile(draws)[:3], rtol=1e-13)
