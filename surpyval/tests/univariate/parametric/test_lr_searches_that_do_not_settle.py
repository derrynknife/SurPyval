"""Bounds whose search for a crossing runs out of steps.

``scipy.optimize.brentq`` stops after 100 steps and raises "Failed to
converge". Where the deviance jumps, and the ends that it is looked for
between are far apart, that is not enough. A bound then uses where the search
is by then, if it is good enough, or is left to another search: it never
raises scipy's error."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate._lr_outline import RegionOutline
from surpyval.univariate.parametric.fitters import _offset_bounds


def test_a_hazard_where_the_deviance_jumps_far_out():
    """0.36 answered. (The numbers need all their digits: the run of steps
    hangs on them.) The right end is by a scan of the region in 50 digits."""
    first = [-0.18061611048107779, -1.1695658366897168]
    first += [-1.1491719770685462, -0.3752172571313922]
    second = [-30.113621198942585, -30.136508376504054]
    second += [-31.68049852156089, -30.22504384724089]
    third = [-330.0547551306804, -330.29831021259116]
    third += [-330.23317647456645, -338.0594315941911]
    model = sp.Gumbel.fit(
        first + second + third,
        c=[-1, 0, 0, 0, -1, 0, -1, 0, -1, 0, 0, 0],
        tr=np.repeat([0.0, -30.0, -330.0], 4),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = model.cb(
            [-30.122776069967173], on="hf", method="lr", alpha_ci=0.01
        )
    np.testing.assert_allclose(np.ravel(got)[1], 1.56979e-4, rtol=1e-4)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_the_end_of_a_slice_at_a_jump_far_out(sign):
    """The slice is inside up to a jump by 0, from a start some 1e17 off, so
    that no digit is lost next to it; what is given is inside, and by it."""
    start, jump = -sign * 2.0**55, sign * 0.1

    def deviance(k, w, at):
        return 1.0 if sign * (at - jump) < 0 else 1e12

    outline = SimpleNamespace(
        deviance=deviance, box=np.array([[-1e30, 1e30]] * 2)
    )
    end = RegionOutline._edge(
        outline, 0, 0.0, start, 3.84, sign, 2.0**40, 1e-3
    )
    assert deviance(0, 0.0, end) < 3.84
    assert abs(end - jump) < 1e-2 * abs(start)


def test_an_end_beside_an_offset_that_is_not_settled_is_left():
    """The offset's own bounds leave what they do not find to the searches."""
    with pytest.raises(_offset_bounds._Left, match="not found"):
        _offset_bounds._settled(
            lambda x: 1e12 if x > 1 / 3 else -1e-12, 0.0, 1e20, 1e-14
        )
    found = _offset_bounds._settled(np.cos, 1.0, 2.0, 1e-13)
    assert found == pytest.approx(np.pi / 2, abs=1e-12)
