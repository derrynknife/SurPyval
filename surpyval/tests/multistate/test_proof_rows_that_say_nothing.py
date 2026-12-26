"""Rows that say nothing, gaps that are equal only to rounding, and a state
that no visit saw where the intensities change with time: what the proofs
and refusals of constant hazards must not be misled by."""

import warnings
from fractions import Fraction

import numpy as np
import pytest

from surpyval import (
    ExponentialPH,
    PanelMultiState,
    ParametricCompetingRisksRegression,
)
from surpyval.multistate import _constant_rates
from surpyval.multistate.panel import _check_panel, _transition_matrix
from surpyval.utils.constant_rates_proof import Rows, has_maximum
from surpyval.utils.no_maximum import NoFiniteMaximumError

BACK = [("a", "b"), ("b", "a")]


@pytest.fixture(autouse=True)
def _quietly():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def test_a_unit_running_at_time_0_does_not_get_a_fit_refused():
    x = [[0, 1], [0, 2], [1, 1], [2, 2], [3, 3], [1, 2], [0, 0]]
    e, c = ["a", "b", "a", "b", None, "a", None], [2, 2, 0, 0, 1, 2, 1]
    model = ParametricCompetingRisksRegression.fit(
        x, [[0]] * 6 + [[1]], e, c=c, model=ExponentialPH
    )
    assert model.neg_ll() == pytest.approx(10.5318, abs=1e-4)


def _with_groups(z):
    design = np.zeros((len(z), 2, 4))
    design[:, 0, 0] = design[:, 1, 2] = 1
    design[:, 0, 1] = design[:, 1, 3] = z
    return design


def test_nor_does_it_hide_a_likelihood_that_rises():
    rows = Rows(
        np.array([2, 2, 1, 1, 0, 0]),
        np.array([0, 1, 0, 1, -1, -1]),
        np.array([0, 0, 1.0, 2, 3, 0]),
        np.array([1.0, 1, 0, 0, 0, 0]),
        np.ones(6),
    )
    design = _with_groups([1.0, 1, 0, 0, 0, 1])
    assert has_maximum(rows, design)[0] is False
    short = Rows(*(v[:-1] for v in rows))
    assert has_maximum(short, design[:-1])[0] is False


def test_rows_that_say_nothing_change_no_answer():
    rng = np.random.default_rng(12)
    said = set()
    for _ in range(120):
        size = int(rng.integers(2, 7))
        kind = rng.integers(0, 3, size)
        rows = Rows(
            kind,
            np.where(kind == 0, -1, rng.integers(0, 2, size)),
            np.where((kind == 2) & (rng.random(size) < 0.7), 0.0, 1.0),
            np.where(kind == 2, 1.0, 0.0),
            np.ones(size),
        )
        z = rng.integers(-1, 2, size).astype(float)
        plain = has_maximum(rows, _with_groups(z))[0]
        # one running at 0 with any covariate, and one of no units
        for time, n in ((0.0, 1.0), (1.0, 0.0)):
            more = Rows(
                np.append(kind, 0),
                np.append(rows.way, -1),
                np.append(rows.time, time),
                np.append(rows.width, 0.0),
                np.append(rows.n, n),
            )
            for new in (-1.0, 0.0, 1.0, 2.0):
                design = _with_groups(np.append(z, new))
                assert has_maximum(more, design)[0] is plain
        said.add(plain)
    assert said == {True, False}


def _pairs(start, unit, counts, **kwargs):
    """Two visits a unit from ``start``: ``counts`` is ``{multiple of
    unit: (moved, all)}``, the same from each state."""
    x, s = [], []
    for times, (moved, every) in counts.items():
        for a, b in ("ab", "ba"):
            for k in range(every):
                x += [start, start + times * unit]
                s += [a, b if k < moved else a]
    return PanelMultiState.fit(
        x, s, np.repeat(np.arange(len(x) // 2), 2), transitions=BACK, **kwargs
    )


def test_gaps_apart_by_more_than_rounding_are_not_one():
    counts = {1: (1, 6), 3: (45, 100)}
    far = _pairs(1e5, 2.0**-34, counts)
    near = _pairs(0.0, 1.0, counts)
    assert near.maximum == "not proven"
    assert far.maximum != "verified"
    # ... and the likelihood of visits far from 0 is that of their gaps
    assert far.neg_ll() == pytest.approx(near.neg_ll(), abs=1e-6)
    far = _pairs(1e5, 1e-9, {1: (20, 100), 1.4: (45, 100)})
    assert far.maximum != "verified"


def test_nor_refused_as_one():
    counts = {1: (0, 6), 3: (55, 100)}
    far = _pairs(1.7e9, 2.0**-21, counts)
    near = _pairs(0.0, 1.0, counts)
    assert far.neg_ll() == pytest.approx(near.neg_ll(), abs=1e-5)


def test_gaps_equal_but_for_the_last_place_are_one():
    x = np.concatenate([k * 0.1 + np.array([0.0, 0.1]) for k in range(40)])
    s = np.array(list("ab" "aa" "ba" "bb" "aa" "bb" "aa" "bb") * 5)
    model = PanelMultiState.fit(
        x, s, np.repeat(np.arange(40), 2), transitions=BACK
    )
    assert np.unique(x[1::2] - x[::2]).size > 1
    assert model.maximum == "verified"


def test_a_ceiling_below_the_likelihood_is_no_proof():
    model = _pairs(0.0, 1.0, {1: (1, 6)})
    data = model._data
    groups = np.zeros(data.intervals().size, dtype=int)
    top, _ = _constant_rates.observed_shares(data, groups)
    assert _constant_rates.shares_gap(data, groups, top) is not None
    assert _constant_rates.shares_gap(data, groups, top + 1e-3) is None


OUT = [("a", "b"), ("b", "d"), ("b", "w")]


def _panel(rows, cuts, transitions=OUT):
    """The checked visits of units seen in a at ``t0`` and in ``s`` at
    ``t1``: ``rows`` of ``(t0, t1, s, how many)``."""
    x, s = [], []
    for t0, t1, last, n in rows:
        x += [t0, t1] * n
        s += ["a", last] * n
    return _check_panel(
        x,
        s,
        np.repeat(np.arange(len(x) // 2), 2),
        None,
        None,
        _transition_matrix(transitions),
        None,
        None,
        cuts,
    )


def test_a_state_never_seen_where_the_intensities_change():
    # The units through b ended in the first period, or the second at last
    first = [(0, 1, "w", 3), (0, 1, "a", 2), (0.9, 2, "d", 2), (1, 2, "a", 4)]
    assert _constant_rates.unseen_state(_panel(first, [1.0])) == "b"
    with pytest.raises(NoFiniteMaximumError, match="in state 'b'"):
        data = _panel(first, [1.0])
        PanelMultiState.fit(
            data.x,
            np.array(data.labels, dtype=object),
            data.unit,
            transitions=OUT,
            pci=[1.0],
        )


def test_nothing_is_said_where_the_last_period_need_not_go_through_it():
    # The unit found in w went through b, in the first period; the one in d
    # may have died from a, in the second
    past = [*OUT, ("a", "d")]
    rows = [(0, 1, "w", 1), (0.5, 2, "d", 1), (1, 2, "a", 1)]
    assert _constant_rates.unseen_state(_panel(rows, [1.0], past)) is None
    assert _constant_rates.unseen_state(_panel(rows, None, past)) == "b"


def test_the_exact_shortfall_that_was_called_verified():
    # 1 of 6 moved over one gap and 45 of 100 over three, from each state:
    # by symmetry lambda = mu, and the best q = exp(-2 lambda g) is a root of
    # a polynomial, by bisection in fractions
    def slope(q):
        out = Fraction(0)
        for k, moved, every in ((1, 1, 6), (3, 45, 100)):
            p = q**k
            out += (
                Fraction(k)
                * p
                * (
                    Fraction(every - moved) / (1 + p)
                    - Fraction(moved) / (1 - p)
                )
            )
        return out

    low, high = Fraction(1, 100), Fraction(99, 100)
    for _ in range(40):
        middle = (low + high) / 2
        up = slope(middle) > 0
        low, high = (middle, high) if up else (low, middle)
    rate = -np.log(float(low)) / 2
    model = _pairs(0.0, 1.0, {1: (1, 6), 3: (45, 100)})
    np.testing.assert_allclose(np.ravel(model.params), rate, rtol=1e-5)
