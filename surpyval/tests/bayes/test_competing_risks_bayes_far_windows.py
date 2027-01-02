"""The chance of a failure found in a window, in the Bayesian competing-risks
likelihood, where another cause comes long before the row's own: nearly all
of it is in the short time before that cause has struck."""

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.competing_risks.parametric._joint_bayes import (
    _STEPS,
    JointCompetingRisksTarget,
    window_log_probability,
)

W, L, K = sp.Weibull, sp.LogNormal, sp.LogLogistic

#: The causes, the first of them the row's own, the window, and the log of
#: the integral of its density times the others' survival in 40 digits
KNOWN = [
    ([(W, 12.158, 12.492), (L, 0.6578, 0.10774)], 0, 10.2767, -22.08191350631),
    ([(L, 1.5273, 0.0803), (W, 1.7972, 17.0524)], 0, 10.0, -61.35743907189),
    (
        [(W, 12.0, 6.0), (W, 3.0, 8.0), (L, 1.0, 0.2)],
        0,
        10.0,
        -9.03833885966,
    ),
    ([(W, 12.0, 6.0), (W, 1.5, 3.0)], 3.0, 10.0, -17.58659877077),
    ([(L, 1.0, 0.3), (W, 1.0, 9.0)], 2.0, 2.5, -520.67482920826),
    # (a window with 1e-10 of the row's own cause, next to F = 1)
    ([(W, 9.0, 12.0), (L, 2.5, 0.4)], 12.0, 14.0, -32.23775216704),
]


def _chance(causes, a, b):
    """The log chance of the window at each of the parameter points."""
    params = [
        [np.atleast_1d(np.asarray(v, dtype=float))[:, None] for v in p]
        for _, *p in causes
    ]
    points = max(len(v) for p in params for v in p)
    params = [[v * np.ones((points, 1)) for v in p] for p in params]
    start = -np.inf if a == 0 else a
    return window_log_probability(
        0,
        np.array([start]),
        np.array([b]),
        [d for d, *_ in causes],
        [0.0] * len(causes),
        params,
    )[:, 0]


@pytest.mark.parametrize("causes, a, b, value", KNOWN)
def test_against_integrals_in_40_digits(causes, a, b, value):
    assert _chance(causes, a, b)[0] == pytest.approx(value, abs=1e-9)


def test_beside_a_steep_law_that_levels_off():
    # Up to its top the integrand is all but level, from an age of 1 to 8
    causes = [(W, 8.0142, 16.4534), (K, 1.0449, 16.2984)]
    assert _chance(causes, 0, 10.0)[0] == pytest.approx(
        -29.866580132017, abs=1e-5
    )


def test_the_row_of_a_fit():
    # -30.8917 before
    target = JointCompetingRisksTarget(
        ["A", "B"],
        [W, L],
        np.array([[10.2767, 10.2767]]),
        np.array([-1]),
        np.ones(1),
        np.array(["A"], dtype=object),
        np.array([[0.0, np.inf]]),
    )
    # (beside points where the causes are close, as on a grid)
    points = np.array(
        [
            [12.158, 12.492, 0.6578, 0.10774],
            [12.0, 2.0, 2.5, 0.5],
            [12.158, 12.492, 0.6578, 0.10774],
        ]
    )
    got = target.log_lik(points)
    np.testing.assert_allclose(got[[0, 2]], -22.08191350631, atol=1e-9)
    assert got[1] == target.log_lik(points[1])[0]


def test_no_jump_where_the_points_are_moved():
    # As the other cause comes ever sooner the nodes on the cause's own
    # probability give way to ones set where the chance is: the likelihood
    # is as smooth there as its rounding, for a curvature by differences
    scale = np.geomspace(20.0, 3.0, 4001)
    values = _chance([(W, 12.0, 6.0), (W, scale, 0.6)], 0, 10.0)
    assert _STEPS[0] < _STEPS[1]
    bends = np.diff(values, 3)
    assert np.max(np.abs(bends)) < 1e-9
    assert np.all(np.diff(values) < 0)


def test_ordinary_windows_are_as_they_were():
    causes = [(W, 12.0, 2.0), (L, 2.5, 0.5)]
    got = [_chance(causes, a, b)[0] for a, b in ((0, 6.0), (4.0, 8.0))]
    np.testing.assert_allclose(got, BEFORE, rtol=1e-15)


#: The two rows above by the rule on the cause's probability alone
BEFORE = [-1.5323667626065098, -1.4695438531926566]
