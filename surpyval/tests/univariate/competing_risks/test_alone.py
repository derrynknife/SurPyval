"""Windows of two causes, of which one alone has no best law: refused only
where the two together are proven to have none
(``competing_risks._alone``)."""

import numpy as np
import pytest

import surpyval as surv
from surpyval.univariate.competing_risks import (
    ParametricCompetingRisks,
    _alone,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.warnings import ignoring_warnings

#: The windows of cause "a" reach past the only one of "b"
WIDE = ([[1, 2]] * 10 + [[5.9, 8]] * 10 + [[5, 6]], ["a"] * 20 + ["b"])


def _fit(rows, causes, c=None, dist=surv.Weibull):
    x = np.array(rows, dtype=float)
    c = [2] * len(x) if c is None else c
    with ignoring_warnings():
        return ParametricCompetingRisks.fit(x, causes, c=c, dist=dist)


def _none(rows, causes, c=None, dist=surv.Weibull, cause="b"):
    x = np.array(rows, dtype=float)
    c = np.array([2] * len(x) if c is None else c)
    e = np.array(causes, dtype=object)
    start = float(dist.support[0])
    seen = _alone.seen_by(
        cause, ["a", "b"], start, x, c, np.ones(len(x)), e, None
    )
    return _alone.proven_none(dist, seen, start)


def test_a_cause_that_would_gather_in_anothers_window_is_fitted():
    """ "b" alone gathers in (5.9, 6]; with the ten units of "a" that failed
    up to 8 that costs more than it gives."""
    assert not _none(*WIDE)
    model = _fit(*WIDE)
    # (Nelder and Mead's method on the likelihood by the trapezium rule)
    assert model.neg_ll() == pytest.approx(44.760439, abs=1e-4)
    np.testing.assert_allclose(
        model.models["b"].params, [11.8277, 4.3465], rtol=1e-3
    )
    # ever more gathered it is far less likely
    assert model.maximum != "no finite maximum"


@pytest.mark.parametrize(
    "rows, c",
    [
        # every window of "a" is over by the time "b" would gather at
        ([[1, 2], [3, 4], [5, 6]], [2, 2, 2]),
        ([[1, 2], [3, 5], [5, 6]], [2, 2, 2]),
        # at a known age, in a window of "a"
        ([[1, 2], [3, 8], [5, 5]], [2, 2, 0]),
    ],
)
def test_no_best_answer(rows, c):
    causes = ["a", "a", "b"]
    assert _none(rows, causes, c)
    with pytest.raises(NoFiniteMaximumError):
        _fit(rows, causes, c)


@pytest.mark.parametrize(
    "rows, causes, c",
    [
        # "b" would gather after 5.5, by when "a" has taken more units
        ([[1, 2], [3, 5.5], [5, 6]], ["a", "a", "b"], [2, 2, 2]),
        # "a" would gather about 7, two years after its window opened
        (
            [[2, 2], [4, 4], [5, 7], [7, 7]],
            [None, "b", "a", None],
            [1, 0, 2, 1],
        ),
    ],
)
def test_gathering_later_than_the_window_opens_proves_nothing(rows, causes, c):
    for cause in "ab":
        assert not _none(rows, causes, c, cause=cause)
    assert np.isfinite(_fit(rows, causes, c).neg_ll())


def test_a_window_that_starts_at_the_known_age_is_not_enough():
    """ "b" failed at 5, and two units of "a" in windows from 5: a law of "b"
    gathered there leaves them no chance."""
    rows, causes = [[1, 2], [5, 8], [5, 9], [5, 5]], ["a", "a", "a", "b"]
    assert not _none(rows, causes, [2, 2, 2, 0])


def test_the_same_chance_at_every_age():
    """Every failure of "b" was found at a first look, and later looks
    found no larger share."""
    rows = [[0, 1], [0, 1], [2, 3], [3, 4], [6, 6], [7, 7]]
    causes, c = ["b", "b", "a", "a", None, None], [-1, -1, 2, 2, 1, 1]
    assert _none(rows, causes, c)
    # a rise with age gives "b" a law
    later = [[0, 9], [0, 9], *rows[2:], [10, 10]]
    assert not _none(later, [*causes, None], [*c, 1])


def test_an_exponential_of_first_looks_alone():
    rows = [[0, 1], [0, 2]]
    assert _none(rows, ["b", "b"], [-1, -1], surv.Exponential)
    assert not _none(rows, ["a", "b"], [-1, -1], surv.Exponential)


def test_few_ages_of_a_family_with_more_parameters():
    """Three parameters for one window: too few to be known well, which does
    not prove that there is no best answer."""
    rows = [[1, 2], [3, 4], [5, 6], [8, 8]]
    model = _fit(rows, ["a", "a", "b", None], [2, 2, 2, 1], surv.ExpoWeibull)
    assert np.isfinite(model.neg_ll())


def test_moves_that_a_law_cannot_be_spread_by_do_not_refuse_the_data():
    from surpyval.multistate import ParametricMultiState

    x = [[1, 2], [5.9, 8], [5.9, 8], [1, 2], [5, 6]]
    with ignoring_warnings():
        model = ParametricMultiState.fit(
            x,
            ["a", "a", "a", "a", "b"],
            ["s"] * 5,
            dist=surv.Weibull,
        )
    assert np.isfinite(model.neg_ll())
