"""Far from the fit, a likelihood never raises (``far.py``): the lists
that say which models are not reached, and why, the check itself, and the
cases ``test_maximum.test_a_fit_says_what_it_reached``, which makes the
check on its own fits, leaves out."""

import math

import numpy as np
import pytest

from surpyval.tests.conformance.far import (
    NOT_REACHED,
    RAISES,
    check_far,
    class_of,
    far_problems,
    reached,
)
from surpyval.tests.conformance.registry import CASES, fitted
from surpyval.tests.conformance.test_maximum import (
    SEARCHES,
    Search,
    _params,
)

_IN_TEST_MAXIMUM = {param.id for param in _params("maximum")}


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(case, id=case.name)
        for case in CASES
        if reached(case) and case.name not in _IN_TEST_MAXIMUM
    ],
)
def test_a_likelihood_never_raises_far_from_the_fit(case):
    model = fitted(case)
    check_far(case, model, SEARCHES[type(model).__name__](model, case.data()))


def test_every_model_is_reached_or_listed():
    classes = {class_of(case) for case in CASES}
    names = {case.name for case in CASES}
    neither = classes - set(SEARCHES) - set(NOT_REACHED)
    assert not neither, (
        f"{sorted(neither)}: give them their likelihood in "
        "test_maximum.SEARCHES, or list them in NOT_REACHED with why"
    )
    for listed in (NOT_REACHED, RAISES):
        gone = set(listed) - names - classes
        assert not gone, f"no longer registered: {sorted(gone)}"


def test_the_check_fails_a_likelihood_that_raises_or_is_minus_inf():
    def overflows(x):
        return math.exp(x[0]) + x[1] ** 2

    def runs_away(x):
        return -np.exp(x[0]) + x[1] ** 2

    def sound(x):
        return np.exp(x[0]) + x[1] ** 2

    at = np.zeros(2)
    raised = far_problems([Search(overflows, at, 1.0)])
    assert raised and all("OverflowError" in p for p in raised)
    away = far_problems([Search(runs_away, at, 1.0)])
    assert away and all(p.endswith("-inf") for p in away)
    assert far_problems([Search(sound, at, 1.0)]) == []
