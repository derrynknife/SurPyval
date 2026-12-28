"""A bootstrap resample in which no unit failed has no step to its hazard."""

import warnings

import numpy as np
import pytest

import surpyval as sp


@pytest.mark.parametrize("c", [[0, 1, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1]])
@pytest.mark.parametrize("on", ["sf", "Hf"])
def test_bounds_of_few_failures(c, on):
    """They raised an IndexError where no coefficient can be estimated."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.IntervalCoxPH.fit(
            [3, 4, 5, 6, 7, 8], Z=np.ones((6, 1)), c=c
        )
        low, high = np.ravel(
            model.cb([10.0], [[1.0]], on=on, n_boot=200, random_state=1)
        )
        at = float(np.ravel(getattr(model, on)([10.0], [[1.0]]))[0])
    assert low <= at <= high
    # (a sixth of the resamples or more have none of one failure)
    if sum(c) == 5:
        assert high == 1.0 if on == "sf" else low == 0.0


def test_a_step_with_no_failures_is_level():
    step = sp.CoxPH.fit(
        [1, 2, 3, 4], Z=[[0.0], [1.0], [1.0], [0.0]]
    )._baseline_step
    found = step(np.array([]), np.array([]), [0.5, np.nan, 7.0])
    np.testing.assert_array_equal(found, [0.0, np.nan, 0.0])
