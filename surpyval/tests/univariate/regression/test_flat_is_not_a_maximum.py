"""A penalised search that ends where its objective is flat in some
direction has not found a maximum, whichever way the curvature there, which
is rounding error, is rounded."""

import numpy as np
import pytest

from surpyval.univariate.regression._group_penalty import solve_grouped
from surpyval.univariate.regression._penalised import solve_penalised
from surpyval.utils.linalg import curves_up

#: 0.3 (a - b)^2 / 2, flat along a = b, as two processors round its Hessian
#: at the end of one ProportionalOdds search: the least eigenvalue is about
#: 6e-16 with the first and -7e-16 with the second
ABOVE = np.array([[3e-1 + 3e-16, -3e-1], [-3e-1, 3e-1 + 3e-16]])
BELOW = np.array([[3e-1 - 3e-16, -3e-1], [-3e-1, 3e-1 - 3e-16]])


def test_the_two_roundings_are_on_either_side_of_zero():
    assert ABOVE[0, 0] > 0.3 > BELOW[0, 0]


@pytest.mark.parametrize("H", [ABOVE, BELOW], ids=["above", "below"])
def test_flat_whichever_way_it_is_rounded(H):
    assert not curves_up(H)


@pytest.mark.parametrize("H", [ABOVE, BELOW], ids=["above", "below"])
@pytest.mark.parametrize("ridge", [0.0, 0.1])
@pytest.mark.parametrize("grouped", [False, True])
def test_a_search_that_ends_on_a_flat_is_not_verified(H, ridge, grouped):
    # ... and with a ridge penalty, which bends it, the same one is
    flat = np.array([[0.3, -0.3], [-0.3, 0.3]])

    def fun(b):
        return 1.0 + 0.5 * float(b @ flat @ b)

    pen, l2 = np.arange(2), np.full(2, ridge)
    start = np.array([1.0, 0.5])
    if grouped:
        found = solve_grouped(
            fun, lambda b: flat @ b, lambda b: H, start, pen, l2,
            [pen], np.zeros(1), 1e-9,
        )  # fmt: skip
    else:
        found = solve_penalised(
            fun, lambda b: flat @ b, lambda b: H, start, pen, np.zeros(2), l2
        )
    assert found.verified == (ridge > 0)


def test_the_scale_of_a_parameter_does_not_count():
    H = np.array([[2.0, 0.6], [0.6, 1.0]])
    size = np.array([1e-9, 1e9])
    assert curves_up(H)
    assert curves_up(H * np.outer(size, size))
    # nearly the same column twice, but not to rounding
    assert curves_up(np.array([[1.0, 1 - 1e-10], [1 - 1e-10, 1.0]]))


@pytest.mark.parametrize(
    "H",
    [
        [[1.0, 2.0], [2.0, 1.0]],
        [[1.0, 0.0], [0.0, 0.0]],
        [[1.0, 0.0], [0.0, -1.0]],
        [[1.0, np.nan], [np.nan, 1.0]],
        [[np.inf, 0.0], [0.0, 1.0]],
    ],
)
def test_no_minimum(H):
    assert not curves_up(H)
