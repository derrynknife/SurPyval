"""Units that leave one state for good, seen at visits or with moves between
two times: refused where the causes that they are have no best laws."""

import numpy as np
import pytest

import surpyval as sp
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway
from surpyval.utils.warnings import ignoring_warnings

OUT = [("a", "d"), ("a", "w")]


def _visits(paths, times):
    x = np.tile(np.asarray(times, dtype=float), len(paths))
    i = np.repeat(np.arange(len(paths)), len(times))
    return x, list("".join(paths)), i


@pytest.mark.parametrize("clock", ["forward", "reset"])
@pytest.mark.parametrize(
    "paths, times",
    [
        # one look, at 2, and some still there: any shapes do
        (["ad", "aw", "aw", "aa", "aa"], [0, 2]),
        # every move of one kind in the last window
        (["add", "add", "aad", "aaw", "aaw"], [0, 1, 3]),
    ],
)
def test_visits(clock, paths, times):
    x, s, i = _visits(paths, times)
    args = dict(transitions=OUT, dist=sp.Weibull, clock=clock)
    with pytest.raises(NoFiniteMaximumError, match="causes together"):
        sp.ParametricPanelMultiState.fit(x, s, i, **args)
    with ignoring_warnings(), fit_anyway():
        model = sp.ParametricPanelMultiState.fit(x, s, i, **args)
    assert np.isfinite(model.neg_ll())
    # nothing is proven of a class with hazards of its own
    mine = type("Mine", (sp.ParametricPanelMultiState,), {"__module__": "u"})
    with ignoring_warnings():
        assert np.isfinite(mine.fit(x, s, i, **args).neg_ll())


def test_moves_between_two_times():
    x = np.array([[0, 1], [0, 1], [1, 3], [1, 3], [1, 3]], dtype=float)
    with pytest.raises(NoFiniteMaximumError):
        sp.ParametricMultiState.fit(
            x, ["d", "d", "d", "w", "w"], ["a"] * 5, dist=sp.Weibull
        )


def test_ordinary_visits_are_fitted():
    paths = ["aadd", "aaaw", "aaww", "aaad", "aaaa", "awww", "addd", "aaaa"]
    x, s, i = _visits(paths, [0, 1, 2, 3])
    with ignoring_warnings():
        model = sp.ParametricPanelMultiState.fit(
            x, s, i, transitions=OUT, dist=sp.Weibull
        )
    assert np.isfinite(model.neg_ll())
