"""The proof that data have no maximum (``utils/no_maximum_proof.py``), on
arrays alone: against every small sample's answer in exact arithmetic, and
that nothing is claimed where the linear programme's word is all there is.
(The regressions' use of it is tested in
``univariate/regression/test_refused_no_maximum.py``.)"""

import itertools
from collections import defaultdict
from fractions import Fraction

import numpy as np
import pytest
from scipy.special import log_ndtr

from surpyval.utils.no_maximum_proof import (
    Model,
    direction_of,
    fractions_of,
    prove,
    raising_direction,
    rows_of,
)

INF = np.inf
WEIBULL = Model(concave=True, link="cloglog")
GUMBEL = Model(log=False, concave=True, link="cloglog")


# -- units that entered late --------------------------------------------------


def _late_answer(sample):
    """What there is to say of a Gumbel with one coefficient a group. The
    rate of each group is its failures over its exposure at the spread
    ``b``, and what is left is a concave function of ``b`` alone."""
    groups = defaultdict(list)
    for code, age, entry, group in sample:
        groups[group].append((code, age, entry))
    if any(all(code for code, *_ in rows) for rows in groups.values()):
        return "none"  # a group with no failure
    # as b grows, the failures count against the last age of their group
    if not any(
        code == 0 and age < max(row[1] for row in rows)
        for rows in groups.values()
        for code, age, _ in rows
    ):
        return "none"
    if any(entry is None for *_, entry, _ in sample):
        return "exists"
    slope = Fraction(0)
    for rows in groups.values():
        failed = [age for code, age, _ in rows if code == 0]
        exposure = sum(age - entry for _, age, entry in rows)
        squares = sum(age**2 - entry**2 for _, age, entry in rows)
        slope += sum(failed) - Fraction(len(failed) * squares, 2 * exposure)
    return "exists" if slope > 0 else "none" if slope < 0 else "tie"


_LATE = [
    (code, age, entry, group)
    for code in (0, 1)
    for age in (1, 2, 3)
    for entry in (None, 0, 1, 2)
    if entry is None or entry < age
    for group in (0, 1)
]


@pytest.mark.parametrize("part", range(4))
def test_every_late_sample_of_three_rows(part):
    said = defaultdict(int)
    for sample in itertools.islice(
        itertools.combinations_with_replacement(_LATE, 3), part, None, 4
    ):
        code, age, entry, group = zip(*sample)
        Z = np.array([group], dtype=float).T
        rows = rows_of(
            age,
            np.where(np.array(code) == 0, age, INF),
            Z if np.ptp(Z) else Z[:, :0],
            opens=[-INF if e is None else e for e in entry],
            start=-INF,
        )
        found = prove(rows, GUMBEL)
        answer = _late_answer(sample)
        assert bool(found.why) == (answer == "none"), sample
        assert found.exists == (answer == "exists"), sample
        assert (found.to_beat is not None) == (answer == "tie"), sample
        said[answer] += 1
    assert min(said.values()) >= 1 and said["exists"] > 400


def test_the_flat_law_of_late_entries_is_looked_at_whatever_the_rank():
    # Three failures hold all three of a, b and gamma, and the likelihood
    # still climbs as the shape goes to 0
    x, c = np.array([5.1, 5.2, 5.1, 10, 10]), np.array([0, 0, 0, 1, 1])
    Z, high = [[0], [0], [1], [0], [1]], np.where(c == 0, x, INF)
    late = rows_of(x, high, Z, opens=np.full(5, 5.0))
    assert prove(late, WEIBULL).why == "late"
    # (one unit watched from the start, and there is a maximum)
    some = rows_of(x, high, Z, opens=[5.0, 5, 5, 5, 0])
    assert prove(some, WEIBULL).exists
    # the best over the rates of the two groups, at each shape
    y, entry = np.log(x), np.log(5.0)
    group = np.array(Z)[:, 0]

    def best(b):
        total = 0.0
        for k in (0, 1):
            fails = (c == 0) & (group == k)
            exposure = np.sum(np.expm1(b * (y - entry))[group == k]) / b
            rate = fails.sum() / exposure
            total += np.sum(np.log(rate) + b * (y - entry)[fails] - y[fails])
            total -= rate * exposure
        return total

    values = [best(b) for b in (4.0, 2.0, 1.0, 0.1, 0.01, 1e-3, 1e-4)]
    assert np.all(np.diff(values) > 0)


def test_the_number_a_fit_has_to_beat_is_the_flat_laws():
    # A sample from those above on which no Gumbel is as likely as a
    # constant hazard, the failures over the time watched
    sample = next(
        sample
        for sample in itertools.combinations_with_replacement(_LATE, 3)
        if _late_answer(sample) == "tie" and not any(k for *_, k in sample)
    )
    code, age, entry, _ = np.array(sample, dtype=float).T
    rows = rows_of(
        age,
        np.where(code == 0, age, INF),
        np.zeros((3, 0)),
        opens=entry,
        start=-INF,
    )
    rate = np.sum(code == 0) / np.sum(age - entry)
    by_hand = np.sum(code == 0) * (1 - np.log(rate))
    assert prove(rows, GUMBEL).to_beat == pytest.approx(by_hand, rel=1e-12)


# -- a direction is refused on only where it is exact -------------------------


def test_the_programmes_own_word_is_not_a_proof():
    # The programme lets the unit running at 3 rise by 1e-9 of Z's spread.
    # There is a maximum, at a shape of 5.469
    x = np.array([1.0, 2, 3, 1])
    Z = np.array([[0], [1], [1], [1e9]])
    rows = rows_of(x, [1, 2, INF, INF], Z)
    assert not prove(rows, WEIBULL).why

    def slopes(b, gamma):
        # of the log-likelihood in b and gamma, with alpha 1 (the unit at
        # Z = 1e9 has no part in it: its hazard is 0)
        z = b * np.log(x) + gamma * Z[:, 0]
        hazard, failed = np.exp(z), np.array([1, 1, 0, 0])
        return (
            np.sum(failed * (np.log(x) + 1 / b) - hazard * np.log(x)),
            np.sum((failed - hazard)[1:3]),
        )

    # (either side of the maximum to the digits given)
    for step in (-0.001, 0.001):
        b, gamma = 5.469 + step, -6.112
        gamma = -np.log(2**b + 3**b)
        slope_b, slope_gamma = slopes(b, gamma)
        assert slope_gamma == pytest.approx(0, abs=1e-12)
        assert np.sign(slope_b) == -np.sign(step)


def test_two_ages_that_differ_in_the_last_digits_are_two():
    Z = [[0], [0], [1]]
    apart = rows_of([1, 1.0000001, 3], [1, 1.0000001, 3], Z)
    found = prove(apart, WEIBULL)
    assert found.exists and not found.why
    assert prove(rows_of([1, 1, 3], [1, 1, 3], Z), WEIBULL).why == "law"


@pytest.mark.parametrize("status", [1, 2, 3, 4])
def test_a_programme_that_is_not_solved_says_nothing(monkeypatch, status):
    import scipy.optimize

    low, high = [1, 2, 3, 2.5], [1, 2, INF, INF]
    Z = [[0], [0], [1], [0]]
    assert prove(rows_of(low, high, Z), WEIBULL).why == "covariates"
    fine = rows_of([1, 2, 3, 4], [1, INF, INF, 4], [[0], [1], [0], [1]])
    assert prove(fine, WEIBULL).exists
    solve = scipy.optimize.linprog

    def unsolved(*args, **kwargs):
        found = solve(*args, **kwargs)
        found.status = status
        return found

    monkeypatch.setattr(scipy.optimize, "linprog", unsolved)
    for rows in (rows_of(low, high, Z), fine):
        found = prove(rows, WEIBULL)
        assert not found.why and not found.exists and found.to_beat is None


def test_a_row_that_says_nothing_is_left_out():
    # running at 0, at its entry, or over its whole window; no unit at all
    rows = rows_of(
        [1, 2, 0, 5, -INF, 3],
        [1, INF, INF, INF, 7, 3],
        np.zeros((6, 1)),
        n=[1, 1, 1, 1, 1, 0],
        opens=[np.nan, np.nan, np.nan, 5, 2, np.nan],
        closes=[np.nan, np.nan, np.nan, np.nan, 7, np.nan],
    )
    assert rows.low.tolist() == [1, 2]
    assert not rows.windows


def test_the_columns_of_a_direction():
    # Two covariates: no failure where the second is 1
    low, high = [1, 2, 3, 3, 4], [1, 2, 3, INF, INF]
    Z = np.array([[0, 0], [1, 0], [0, 0], [1, 1], [0, 1]])
    rows = rows_of(low, high, Z)
    for spread in (False, True):
        moved = raising_direction(Model(), rows, spread)
        assert moved.tolist() == [False, True]
    # one failure in that group, and there is none
    high = [1, 2, 3, 3, INF]
    assert raising_direction(Model(), rows_of(low, high, Z), False) is None
    # one age explains every failure: only the law moves
    rows = rows_of([2, 2, 1], [2, 2, INF], np.array([[0], [1], [0]]))
    assert raising_direction(Model(), rows, True).tolist() == [False]
    assert raising_direction(Model(), rows, False) is None


@pytest.mark.parametrize("power", [True, False])
def test_the_directions_of_a_counting_process(power):
    # Units watched to 5 with events at a rate of exp(a + gamma Z) times a
    # power of the age, or exp(b t): the second group has no event
    event, group = np.array([1.0, 2.0, 4.0]), np.array([0.0, 0.0, 1.0])
    ends = np.array([5.0, 5.0])

    def log_lik(a, b, gamma):
        units = np.exp(a + gamma * np.array([0.0, 1.0]))
        if power:
            at = np.log(b) + (b - 1) * np.log(event)
            expected = units * ends**b
        else:
            at = b * event
            expected = units * np.expm1(b * ends) / b
        return np.sum(at + a + gamma * group) - np.sum(expected)

    for groups, moves in ((group, False), (np.zeros(3), True)):
        group = groups
        if power:
            low = np.r_[event, ends]
            Z = np.r_[groups, 0, 1][:, None]
        else:
            # (the rate may fall with the age: each unit's start as well)
            low = np.r_[event, ends, ends]
            age = np.r_[event, ends, 0, 0]
            Z = np.column_stack([age, np.r_[groups, 0, 1, 0, 1]])
        high = np.r_[event, np.full(low.size - 3, INF)]
        found = raising_direction(Model(), rows_of(low, high, Z), power)
        assert (found is not None) == moves
        values = [log_lik(-1.0, 0.7, -s) for s in (0, 1, 2, 4, 8)]
        assert np.all(np.diff(values) > 0) == moves
        if moves:
            assert found.tolist() == ([True] if power else [False, True])


# -- units seen through windows -----------------------------------------------


def _log_lik(rows, a, b, gamma):
    """The log-likelihood of a law whose ``z = a + b y + gamma Z`` is
    normal, ``y`` the age itself: each unit's share of its window."""
    shift = a + rows.Z @ gamma

    def log_between(low, high):
        low, high = shift + b * low, shift + b * high
        # the tail that has the digits
        low, high = np.where(low > 0, -high, low), np.where(
            low > 0, -low, high
        )
        top, less = log_ndtr(high), log_ndtr(low)
        return top + np.log1p(-np.exp(less - top))

    low = np.where(rows.has_low, rows.low, rows.opens)
    high = np.where(rows.has_high, rows.high, rows.closes)
    at = shift + b * low
    with np.errstate(all="ignore"):
        inside = np.where(
            rows.exact,
            np.log(b / np.sqrt(2 * np.pi)) - at**2 / 2,
            log_between(low, high),
        )
        return float(np.sum(inside - log_between(rows.opens, rows.closes)))


_SEEN = [
    (low, high, late, close)
    for low, high in [(2, 2), (3, 3), (2, INF), (3, INF)]
    + [(-INF, 2), (-INF, 3), (2, 3)]
    for late in (-INF, 1)
    for close in (INF, 4)
]


@pytest.mark.parametrize("groups", [(0, 0), (0, 1)])
def test_every_two_rows_seen_through_windows(groups):
    # Along each direction there is said to be no maximum for. (A row that
    # does not move is worked out to the rounding of the steps' own size.)
    steps = np.array([0, 0.25, 0.5, 1, 2, 4, 8, 1e3, 1e6, 1e12])
    rounding = 1e-9 + 1e-15 * steps[1:]
    said = defaultdict(int)
    Z = np.array([groups], dtype=float).T
    for sample in itertools.combinations_with_replacement(_SEEN, 2):
        low, high, late, close = np.array(sample, dtype=float).T
        rows = rows_of(
            low, high, Z if np.ptp(Z) else Z[:, :0], None, late, close, -INF
        )
        found = prove(rows, Model(log=False))
        said[found.why] += 1
        if not found.why:
            continue
        da, db, dgamma = found.along[0], found.along[1], found.along[2:]
        for a, b, gamma in [(-2.0, 1.0, 0.0), (0.5, 0.3, 1.0), (-9, 3, -1.0)]:
            values = np.array(
                [
                    _log_lik(rows, a + s * da, b + s * db, gamma + s * dgamma)
                    for s in steps
                ]
            )
            if db == 0 or not rows.exact.any():
                # never down, and up
                assert db == 0 or not rows.windows
                assert np.all(np.diff(values) >= -rounding), sample
                assert values[-1] > values[0], sample
            else:
                # no limit, though a failure just past its entry may lower
                # it at first
                assert values[-1] > values[-2] + 10 > np.max(values[:-2])
    assert said["law"] and said["covariates"] and said[""]


def test_a_failure_just_past_its_entry_is_lowered_before_it_is_raised():
    # Entered at 4.9 and failed at 5: along the law that tightens on 5 the
    # log-likelihood falls from 0.8 to -8.8 first, and has no limit all the
    # same
    rows = rows_of([5], [5], np.zeros((1, 0)), opens=[4.9], start=-INF)
    found = prove(rows, Model(log=False))
    assert found.why == "law" and found.along.tolist() == [-5, 1]
    none = np.zeros(0)
    values = [
        _log_lik(rows, 5 - 5 * b, b, none) for b in (5, 20, 100, 1e8, 1e12)
    ]
    assert values[2] < values[1] < values[0] < values[3] < values[4]


def test_windows_and_a_law_whose_shares_may_fall():
    # Not log-concave: the covariates alone prove nothing, nor does a law
    # that tightens on no exact failure; one that does, does
    model = Model(log_concave=False)
    low, high, Z = [1, 2, 3, 3], [1, 2, INF, INF], [[0], [0], [1], [1]]
    assert prove(rows_of(low, high, Z), model).why == "covariates"
    seen = rows_of(low, high, Z, opens=[0, 1, 1, 0])
    assert not prove(seen, model).why
    on_one = rows_of([1, 2], [1, 2], [[0], [1]], opens=[0.5, 0])
    assert prove(on_one, model).why == "law"
    ranges = rows_of([1, 2], [2, 3], [[0], [1]], opens=[0.5, 0])
    assert not prove(ranges, model).why


# -- rows that all but tie ----------------------------------------------------


@pytest.mark.parametrize("hair", [1e-7, 1e-9, 1e-12])
def test_groups_a_hair_apart_are_told_apart(hair):
    """Failed by 1, or still running at 1, at covariates that differ by less
    than the linear programme can tell: the exact arithmetic decides."""
    ran = [0.0, 1.0, 2.0]
    for by, apart in ((hair, True), (-hair, False)):
        Z = np.array([*ran, 2.0 + by, 3.0])[:, None]
        rows = rows_of([1, 1, 1, 0, 0], [INF, INF, INF, 1, 1], Z)
        d = direction_of(Model(), rows)
        assert (d is not None) == apart
        moves = raising_direction(Model(), rows, spread=False)
        assert (moves is not None) == apart
        if apart:
            assert d.shape == (1,) and d[0] > 0


def test_a_column_without_weight_may_tell_two_rows_apart():
    # The second column separates all but two rows, which are 1e-9 the
    # wrong way in it and 1 apart in the first
    Z = np.array([[1, 1.0], [0, 1 - 1e-9], [0, 0], [2, 0], [0, 2], [2, 2]])
    rows = rows_of([0, 1, 1, 1, 0, 0], [1, INF, INF, INF, 1, 1], Z)
    d = direction_of(Model(), rows)
    assert d is not None
    v = Z @ (d / d[1])
    assert max(v[1:4]) <= min(v[[0, 4, 5]])
    rows = rows._replace(Z=Z[:, 1:])
    assert direction_of(Model(), rows) is not None
    wrong = Z[:, 1:].copy()
    wrong[0] = 1 - 2e-9
    assert direction_of(Model(), rows._replace(Z=wrong)) is None


def test_differences_are_worked_out_in_fractions():
    # 0.3 - 0.1 and 0.2 are one number, though not as doubles
    given = np.array([[0.3], [0.1], [0.2], [0.0]])
    exact = fractions_of(given)
    assert exact[0, 0] == Fraction(3, 10)
    Z = np.array([given[0] - given[1], given[2] - given[3]])
    assert Z[0, 0] != Z[1, 0]
    rows = rows_of([1, 0], [INF, 1], Z)
    assert direction_of(Model(), rows) is not None

    def worked_out():
        return np.array([exact[0] - exact[1], exact[2] - exact[3]])

    assert direction_of(Model(), rows, worked_out) is None
