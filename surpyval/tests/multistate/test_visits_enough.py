"""Which visits are enough for a maximum under constant intensities, and
which are proven to have none (``multistate._constant_rates.seen_later``,
``unseen_state``, ``_two_way_proof.has_maximum``)."""

import warnings

import numpy as np
import pytest
from scipy.linalg import expm

from surpyval import PanelMultiState
from surpyval.multistate import _constant_rates
from surpyval.multistate import _two_way_proof as two_way
from surpyval.multistate.panel import _check_panel, _transition_matrix
from surpyval.utils.no_maximum import NoFiniteMaximumError

BACK = [("a", "b"), ("b", "a")]
ILL = [("a", "b"), ("a", "d"), ("b", "d")]
LONG = [("a", "b"), ("b", "c"), ("a", "c"), ("b", "d"), ("c", "d")]


@pytest.fixture(autouse=True)
def _quietly():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _pairs(*gaps):
    """Units seen twice each: ``(first, second, time between)``."""
    x, s, i = [], [], []
    for k, (a, b, t) in enumerate(gaps):
        x += [0.0, float(t)]
        s += [a, b]
        i += [k, k]
    return x, s, i


def _panel(gaps, moves, obstype=None, pci=None):
    x, s, i = _pairs(*gaps)
    return _check_panel(
        x, s, i, None, obstype, _transition_matrix(moves), None, None, pci
    )


def _log_lik(gaps, moves, rates):
    states = sorted({s for pair in moves for s in pair})
    Q = np.zeros((len(states),) * 2)
    for (a, b), rate in zip(moves, rates):
        Q[states.index(a), states.index(b)] = rate
    Q -= np.diag(Q.sum(axis=1))
    chance = [
        expm(Q * t)[states.index(a), states.index(b)] for a, b, t in gaps
    ]
    with np.errstate(divide="ignore"):
        return float(np.sum(np.log(np.maximum(chance, 0.0))))


# -- two states with a way back


def test_two_states_that_every_gap_ends_in_one_of():
    gaps = [("a", "b", 1), ("b", "b", 2), ("a", "b", 3)]
    data = two_way.gaps_of(_panel(gaps, BACK))
    assert two_way.has_maximum(data) is False
    x, s, i = _pairs(*gaps)
    with pytest.raises(NoFiniteMaximumError, match="in state 'b' at every"):
        PanelMultiState.fit(x, s, i, transitions=BACK)
    # nobody moved: intensities of 0
    stayed = two_way.gaps_of(_panel([("b", "b", 1), ("b", "b", 2)], BACK))
    assert two_way.has_maximum(stayed) is True


def test_visits_that_agree_after_the_shortest_gap_are_enough():
    rng = np.random.default_rng(20)
    agreed = 0
    for _ in range(200):
        t = np.sort(np.exp(rng.normal(0, 1, 3)))
        data = two_way.TwoWay(t, rng.integers(0, 4, (3, 4)))
        ends = data.seen[:, [1, 3]].sum() / data.seen.sum()
        if not two_way._agreement(data) or ends in (0, 1):
            continue
        agreed += 1
        n = data.seen.sum()
        limit = n * (ends * np.log(ends) + (1 - ends) * np.log1p(-ends))
        above = [
            data.log_likelihood(s * ends, s * (1 - ends))
            for s in np.linspace(0.5, 30, 400) / t[0]
        ]
        assert max(above) > limit
    assert agreed > 50


def test_one_length_of_gap_from_one_state():
    """Two units of three moved: any intensities with that chance."""
    gaps = [("a", "b", 1), ("a", "b", 1), ("a", "a", 1)]
    assert two_way.has_maximum(two_way.gaps_of(_panel(gaps, BACK))) is True


@pytest.mark.parametrize("groups", [1, 2, 3])
def test_no_limit_to_the_number_of_peaks(groups):
    """A peak for each length of gap, where each is 10,000 times the one
    before: docs/proofs/multistate.rst."""
    t = 1e4 ** np.arange(groups + 1.0)
    seen = [[4, 1, 1, 4]] + [[4, 0, 0, 4]] * groups
    data = two_way.TwoWay(t, seen)
    s = np.exp(np.linspace(np.log(1e-3 / t[-1]), np.log(30.0), 20_000))
    value = np.array([data.log_likelihood(v / 2, v / 2) for v in s])
    up = np.diff(value) > 0
    assert np.sum(up[:-1] & ~up[1:]) == groups + 1
    # and at each the shares of the two states are at their best too
    for k in np.flatnonzero(up[:-1] & ~up[1:]) + 1:
        for share in (0.49, 0.51):
            other = data.log_likelihood(s[k] * share, s[k] * (1 - share))
            assert other < value[k]


# -- no way back


def test_every_state_left_was_seen_at_a_later_visit():
    assert _constant_rates.seen_later(
        _panel([("a", "a", 1), ("a", "b", 1), ("b", "d", 2)], ILL)
    )
    # nobody is known to have stayed in "b", or in "a"
    never_b = [("a", "a", 1), ("b", "d", 2)]
    assert not _constant_rates.seen_later(_panel(never_b, ILL))
    assert not _constant_rates.seen_later(
        _panel([("a", "b", 1), ("b", "d", 1)], ILL)
    )
    # nor is it enough with a way back
    assert not _constant_rates.seen_later(
        _panel([("a", "a", 1), ("b", "b", 1)], BACK)
    )
    # a state that no unit can come to need not be seen
    assert _constant_rates.seen_later(
        _panel([("b", "b", 1), ("b", "d", 2)], ILL)
    )


def test_the_likelihood_then_falls_as_the_intensities_run_off():
    rng = np.random.default_rng(21)
    tried = 0
    while tried < 60:
        gaps = []
        for _ in range(int(rng.integers(3, 7))):
            a = int(rng.integers(0, 3))
            b = int(rng.integers(a, 4))
            gaps.append(("abcd"[a], "abcd"[b], rng.exponential(1.0) + 0.05))
        if not _constant_rates.seen_later(_panel(gaps, LONG)):
            continue
        tried += 1
        been = {a for a, _, _ in gaps}
        inside = max(
            _log_lik(gaps, LONG, np.exp(rng.normal(-0.5, 1, 5)))
            for _ in range(60)
        )
        for _ in range(20):
            # (of the states that a unit was in alone: more may not matter)
            up = rng.random(5) < 0.5
            up[rng.choice([k for k, m in enumerate(LONG) if m[0] in been])] = 1
            rates = np.exp(rng.normal(0, 1, 5)) * np.where(up, 1e6, 1.0)
            assert _log_lik(gaps, LONG, rates) < inside


def test_intensities_of_a_period_need_a_unit_that_stayed_in_it():
    gaps = [("a", "a", 1), ("a", "b", 3), ("b", "b", 1), ("a", "d", 3)]
    assert _constant_rates.seen_later(_panel(gaps, ILL))
    assert not _constant_rates.seen_later(_panel(gaps, ILL, pci=[2.0]))
    longer = [*gaps, ("a", "a", 3), ("b", "b", 3)]
    assert _constant_rates.seen_later(_panel(longer, ILL, pci=[2.0]))


def test_a_state_that_only_first_visits_saw():
    """The units that started ill had all died by the next visit: the sooner
    the better."""
    gaps = [("a", "a", 1), ("a", "d", 2), ("b", "d", 1), ("b", "d", 3)]
    assert _constant_rates.unseen_state(_panel(gaps, ILL)) == "b"
    at = [0.2, 0.1, 0.5]
    risen = [
        _log_lik(gaps, ILL, [*at[:2], at[2] * by]) for by in (1, 3, 9, 27)
    ]
    assert np.all(np.diff(risen) > 0)
    x, s, i = _pairs(*gaps)
    with pytest.raises(NoFiniteMaximumError, match="'b' had left it"):
        PanelMultiState.fit(x, s, i, transitions=ILL)
    # one death at a known time, and the intensity has a best value
    timed = ["panel"] * 6 + ["panel", "exact_entry"]
    if _constant_rates.unseen_state(_panel(gaps, ILL, timed)) is not None:
        pytest.fail("the time of a death says how long it took")
    assert _constant_rates.unseen_state(
        _panel([*gaps, ("b", "b", 1)], ILL)
    ) is (None)
