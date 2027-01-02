"""The parts of the two proofs for counts in windows, each by itself: a
ceiling is slack in a wide box, and a fault in it does not show there."""

import numpy as np
import pytest

from surpyval.univariate.parametric import _beta_geometric_windows as bg
from surpyval.univariate.parametric import _negative_binomial_windows as nb

INF = np.inf


def rows(of, *each):
    """Rows of (first, last, low, high, n)."""
    return of._Rows(*np.array(each, dtype=float).T)


def mixed(of):
    """Windows of each kind, and rows that end and that do not."""
    return rows(
        of,
        (0, 0, 0, INF, 3),
        (1, 3, 0, INF, 2),
        (4, INF, 0, INF, 2),
        (2, 2, 1, 9, 4),
        (5, 7, 0, 9, 1),
        (6, INF, 3, INF, 2),
        (3, 3, 2, INF, 1),
    )


@pytest.mark.parametrize("largest", [0, 1, 2])
def test_the_most_of_each_chance_over_a_box(largest):
    """K and the k_j of Theorem 28 are no less than what they bound."""
    data = mixed(bg)
    square = bg._Square(data, largest)
    rng = np.random.default_rng(largest)
    high = -rng.exponential(1.5, (40, 2))
    low = high - rng.uniform(0.05, 2.0, (40, 2))
    box = np.column_stack([low[:, 0], high[:, 0], low[:, 1], high[:, 1]])
    most = square._low(box)
    seen = 0
    for i, j in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        a, b = bg._member(largest, box[:, i], box[:, 2 + j])
        fails = a[:, None] / (a[:, None] + b[:, None] + data.j)
        assert np.all(most.fails >= fails)
        for (s, t, _), odds in zip(data.sets, most.odds):
            passed = np.cumprod(1.0 - fails[:, s:], axis=1)[:, t - s]
            known = ~np.isnan(odds)
            seen += int(np.sum(known))
            assert np.all((odds >= passed / (1.0 - passed))[known])
    assert seen > 50


@pytest.mark.parametrize("largest", [0, 2])
def test_a_box_with_a_at_0_is_written_the_first_way(largest):
    square = bg._Square(mixed(bg), largest)
    most = square._low(np.array([[-INF, -0.1, -3.0, -0.1]]))
    assert all(np.all(np.isnan(odds)) for odds in most.odds)


def test_a_ceiling_over_a_tiny_box_is_the_highest_value_there():
    """To less than 1e-7, and not below it: at a corner, as the box is too
    small for a bend."""
    rng = np.random.default_rng(3)

    def highest(of, at):
        ends = [at + 2e-6 * np.array(k) - 1e-6 for k in np.ndindex(2, 2)]
        return np.max([of.at(e[:, 0], e[:, 1])[0] for e in ends], axis=0)

    data = mixed(bg)
    for largest in range(3):
        square = bg._Square(data, largest)
        at = -rng.uniform(0.2, 3.0, (20, 2))
        box = np.repeat(at, 2, axis=1) + np.tile([-1e-6, 1e-6], 2)
        top, value = square.ceilings(box)[0], highest(square, at)
        assert np.all(top >= value) and np.all(top < value + 2e-8)
    data = mixed(nb)
    at = np.column_stack([rng.uniform(-3, 2, 20), -rng.uniform(0.1, 2, 20)])
    box = np.repeat(at, 2, axis=1) + np.tile([-1e-6, 1e-6], 2)
    top, value = data.fine(box)[0], highest(data, at)
    # (its slopes are chords of a step of 1e-4)
    assert np.all(top >= value) and np.all(top < value + 5e-8)


def test_the_failures_after_the_first_trial_next_to_a_and_b_at_0():
    """The delta of Theorem 29 (c)."""
    data = rows(bg, (0, 6, 0, INF, 9), (1, INF, 0, INF, 1))
    box = np.array([[-INF, 0.0, -INF, 0.0]])
    top = bg._Square(data, 0).ceilings(box)[0][0]
    a = np.exp(-np.linspace(0, 6, 25))[:, None]
    for b in np.exp(-np.linspace(0, 6, 25)):
        assert np.all(data.value(a, np.full(a.shape, b))[0] <= top)


#: Data whose best answer has 1, ``a`` or ``b`` for the largest of the three
BEST = {
    0: [(0, 0, 0, INF, 50), (1, 1, 0, INF, 9), (2, 2, 0, INF, 4)]
    + [(3, 3, 0, INF, 2), (9, INF, 0, INF, 12), (6, 6, 1, 20, 1)],
    1: [(0, 0, 0, INF, 600), (1, 1, 0, INF, 90), (2, 2, 0, INF, 22)]
    + [(3, 3, 0, INF, 8), (5, 5, 1, 20, 3)],
    2: [(0, 0, 0, INF, 30), (3, 3, 0, INF, 20), (9, 9, 0, INF, 14)]
    + [(20, 20, 0, INF, 9), (60, 60, 0, INF, 4), (30, 30, 2, 90, 3)],
}


@pytest.mark.parametrize("largest", [0, 1, 2])
def test_a_better_member_in_any_square_is_not_passed_over(largest):
    data = rows(bg, *BEST[largest])
    top, best, on_edge = bg.highest(data)
    assert not on_edge and np.argmax([1.0, *best]) == largest
    assert bg._over_every_law(data, top - 1e-3, 6000) is None


#: All mass to a Poisson, or to a Geometric: no best answer
NONE = {
    nb: [(1, 1, 0, 20, 30), (2, 2, 0, 20, 30), (3, 3, 1, 20, 5)],
    bg: [(0, 0, 0, 40, 16), (1, 1, 0, 40, 8), (2, 2, 0, 40, 5)]
    + [(3, 3, 0, 40, 3), (4, 4, 0, 40, 1)],
}


@pytest.mark.parametrize("of", [nb, bg])
def test_a_law_at_an_edge_may_not_be_above_the_fit_at_all(of):
    """Not by the 1e-6 that a member may."""
    data = rows(of, *NONE[of])
    best = max(edge.log_likelihood for edge in of.edges(data))
    assert of._over_every_law(data, best - 3e-7) is None
    assert of._over_every_law(data, best + 1e-4) is not None


@pytest.mark.parametrize("of", [nb, bg])
def test_no_member_below_a_law_at_an_edge_is_given(of, monkeypatch):
    data = rows(of, *NONE[of])
    best = max(edge.log_likelihood for edge in of.edges(data))
    monkeypatch.setattr(of, "windowed", lambda _: data)
    if of is bg:
        # (its climb ends at the edge, and says so)
        found = best - 0.1, np.ones(2), False
        monkeypatch.setattr(of, "highest", lambda _: found)
    assert of.member_above(None, best - 1.0) is None
