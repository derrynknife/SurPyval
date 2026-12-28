"""Two states, each left for the other, seen at visits any time apart: the
ceiling over every pair of intensities, whether there is a maximum, and the
start that finds it (``surpyval.multistate._two_way_proof``)."""

import warnings

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.optimize import minimize

from surpyval import PanelMultiState
from surpyval.multistate import _two_way_proof as proof
from surpyval.multistate._constant_rates import checked_gap
from surpyval.utils.no_maximum import NoFiniteMaximumError

BACK = [("a", "b"), ("b", "a")]


def _fit(t, seen, **kwargs):
    """The fit to units seen twice each: ``seen`` counts those that went
    ``aa, ab, ba, bb`` over each of the gaps ``t``."""
    x, s = [], []
    for gap, counts in zip(t, seen):
        for pair, n in zip(("aa", "ab", "ba", "bb"), counts):
            x += [0.0, gap] * int(n)
            s += list(pair) * int(n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PanelMultiState.fit(
            x, s, np.repeat(np.arange(len(x) // 2), 2), transitions=BACK
        )


def _random(rng, most=12):
    k = int(rng.integers(2, most))
    seen = np.zeros((k, 4))
    seen[np.arange(k), rng.integers(0, 4, k)] = rng.integers(1, 4, k)
    return np.exp(rng.normal(0, 1, k)), seen


def test_the_likelihood_is_the_markov_chains():
    data = proof.TwoWay([0.3, 2.0], [[3, 1, 2, 4], [1, 2, 0, 5]])
    lam, mu = 0.7, 0.4
    Q = np.array([[-lam, lam], [mu, -mu]])
    want = sum(
        float(n @ np.log(expm(Q * t).ravel()))
        for t, n in zip(data.t, data.seen)
    )
    assert data.log_likelihood(lam, mu) == pytest.approx(want, abs=1e-12)
    level, a, b = proof.highest_seen(data)
    assert level == pytest.approx(data.log_likelihood(a, b), abs=1e-10)


def test_no_value_is_above_a_ceiling():
    rng = np.random.default_rng(1)
    for _ in range(40):
        data = proof.TwoWay(*_random(rng))
        s0 = np.exp(rng.normal(0, 1.5, 6))
        s1 = s0 * np.exp(rng.exponential(0.7, 6))
        s0[0], s1[1] = 0.0, np.inf
        top = data.ceilings(s0, s1)
        for low, high, most in zip(s0, s1, top):
            end = min(high, low + 50.0)
            for _ in range(20):
                s, pi = rng.uniform(low, end), rng.uniform()
                value = data.log_likelihood(s * pi, s * (1 - pi))
                assert value <= most + 1e-9


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_fits_are_proven(seed):
    rng = np.random.default_rng(seed)
    lam, mu = rng.uniform(0.3, 1.5, 2)
    Q = np.array([[-lam, lam], [mu, -mu]])
    t = rng.exponential(1.0, 40) + 0.05
    seen = np.zeros((40, 4))
    for k, gap in enumerate(t):
        a = rng.integers(2)
        seen[k, 2 * a + int(rng.random() < expm(Q * gap)[a, 1])] = 1
    model = _fit(t, seen)
    gap = checked_gap(model)
    assert gap is not None and 0 <= gap <= 1e-6
    data = proof.TwoWay(t, seen)
    for _ in range(4):
        found = minimize(
            lambda u: -data.log_likelihood(*np.exp(u)),
            rng.normal(0, 1, 2),
            method="Nelder-Mead",
        )
        assert -found.fun <= model.log_likelihood + gap + 1e-9
    # a tenth off, and it is not
    assert proof.shortfall(data, *(np.ravel(model.params) * 1.1)) is None


def test_a_likelihood_with_two_peaks_is_fitted_at_the_higher():
    # Along the two intensities together there are peaks at 0.23 and 42.
    # (Found by a search of random data, seed 1, for the deepest valley.)
    t = [0.051, 0.69, 0.012, 0.984, 0.427, 0.399]
    seen = [
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [1, 0, 0, 0],
        [0, 0, 0, 3],
        [2, 0, 0, 0],
        [0, 0, 0, 2],
    ]
    data = proof.TwoWay(t, seen)

    def profile(s):
        pi = np.linspace(0.001, 0.999, 999)
        return max(data.log_likelihood(s * p, s * (1 - p)) for p in pi)

    low, valley, high = profile(0.23), profile(4.0), profile(42.0)
    assert valley < min(low, high) - 0.3
    model = _fit(t, seen)
    assert model.log_likelihood >= max(low, high) - 1e-6
    assert checked_gap(model) is not None


def test_whether_there_is_a_maximum():
    rng = np.random.default_rng(5)
    said = {True: 0, False: 0, None: 0}
    s = np.exp(np.linspace(-6, 5, 150))
    grid = np.linspace(0.002, 0.998, 250)
    for _ in range(80):
        data = proof.TwoWay(*_random(rng))
        exists = proof.has_maximum(data)
        said[exists] += 1
        n, h = data.seen.sum(), data.seen[:, [1, 3]].sum() / data.seen.sum()
        if exists is None or h in (0.0, 1.0):
            continue
        limit = n * (h * np.log(h) + (1 - h) * np.log(1 - h))
        # (the limit's own share too: some do better than it by very little)
        shares = np.append(grid, h)
        F = -np.expm1(-s[:, None] * data.t)
        value = np.log(F) @ data.moves
        value = value[:, None] + data.n12 * np.log(shares)
        value = value + data.n21 * np.log1p(-shares)
        for n_, p in (
            (data.seen[:, 0], shares),
            (data.seen[:, 3], 1 - shares),
        ):
            value += np.tensordot(
                np.log1p(-F[:, :, None] * p), n_, axes=(1, 0)
            )
        if exists:
            assert value.max() > limit
        else:
            assert value.max() <= limit + 1e-9
    assert min(said[True], said[False]) > 15


def test_visits_with_no_maximum_are_refused():
    # Seen in the other state more often after the shorter gap
    t, seen = [1.0, 2.0], [[1, 4, 4, 1], [3, 2, 2, 3]]
    with pytest.raises(NoFiniteMaximumError, match="nothing of that at"):
        _fit(t, seen)
    model = _fit(t, seen[::-1])
    assert checked_gap(model) is not None


def test_what_it_is_not_asked_of():
    model = _fit([1.0, 2.0], [[4, 1, 1, 4], [3, 2, 2, 3]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        three = PanelMultiState.fit(
            [0, 1, 2.5] * 4,
            list("aab" "abb" "bbd" "aad"),
            np.repeat(range(4), 3),
            transitions=[*BACK, ("a", "d"), ("b", "d")],
        )
        periods = PanelMultiState.fit(
            [0, 1, 3, 4.5] * 4,
            list("aabb" "abba" "bbab" "aabb"),
            np.repeat(range(4), 4),
            transitions=BACK,
            pci=[2.0],
        )
    assert checked_gap(model) is not None
    assert checked_gap(three) is None
    assert checked_gap(periods) is None


def test_many_lengths_are_worked_out_a_part_at_a_time(monkeypatch):
    """With visits at measured times each gap has a length of its own."""
    rng = np.random.default_rng(30)
    seen = np.zeros((500, 4))
    seen[np.arange(500), rng.integers(0, 4, 500)] = 1.0
    data = proof.TwoWay(np.sort(rng.exponential(1.0, 500)) + 0.01, seen)
    s0, s1 = np.array([0.0, 0.5, 1.0, 4.0]), np.array([0.5, 1.0, 4.0, np.inf])
    whole, top = proof.highest_seen(data), data.ceilings(s0, s1)
    monkeypatch.setattr(proof, "_AT_ONCE", 5000)
    np.testing.assert_allclose(proof.highest_seen(data), whole, rtol=1e-12)
    monkeypatch.setattr(proof, "_AT_ONCE", 500)
    np.testing.assert_allclose(data.ceilings(s0, s1), top, rtol=1e-12)


def test_as_many_found_as_moved_is_not_enough():
    """With gaps of two lengths, as many as moved proves nothing."""
    pair = [[1, 1, 0, 0], [1, 1, 0, 0]]
    assert not proof._agreement(proof.TwoWay([1.0, 2.0], pair))
    assert proof._agreement(proof.TwoWay([1.0, 2.0], [[2, 1, 0, 0], pair[1]]))


def test_a_fit_as_high_as_its_limit_is_not_proven():
    """The best intensities are without end here, and the ones asked about
    are within 1e-10 of them: that is no maximum."""
    data = proof.TwoWay([1.0], [[1, 1, 1, 1]])
    limit = 4 * np.log(0.5)
    level = data.log_likelihood(6.0, 6.0)
    assert limit - 1e-9 < level < limit
    assert proof.shortfall(data, 6.0, 6.0) is None


def test_ceilings_far_past_every_visit_say_nothing_of_overflow():
    """At rates by which a gap holds a thousand moves: numpy's own warning
    came out of ``maximum_check()``."""
    data = proof.TwoWay([1.0, 2.0], [[2, 2, 1, 2], [3, 3, 4, 3]])
    s0, s1 = np.array([1.0, 600.0, 2000.0]), np.array([600.0, 2000.0, 1e5])
    with np.errstate(over="raise"):
        top = data.ceilings(s0, s1)
    # (far out only the shares of the states count)
    far = proof.TwoWay([1.0], [data.seen.sum(axis=0)])
    np.testing.assert_allclose(top[2], far.ceilings(s0[2:], s1[2:])[0])
    for rate, high in ((300.0, top[0]), (1000.0, top[1]), (5e4, top[2])):
        for share in (0.3, 0.5, 0.7):
            low = data.log_likelihood(rate * share, rate * (1 - share))
            assert low <= high + 1e-9
