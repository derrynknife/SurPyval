"""What a second reading found at 1ff412cc: a highest point that is only
tended to, called one that exists. Both functions are made of
``enclosures`` alone and have a finite upper end everywhere."""

import numpy as np
import pytest

from surpyval.utils import box_proof as bp
from surpyval.utils import enclosures as en


@pytest.mark.parametrize("at", [-1e-3, -0.02])
def test_a_jump_through_an_inverse(at):
    """It tends to 0 as p rises to 0, and is below 0 at every p."""

    def terms(p):
        return en.log_expit(-p[0].inverse()) - p[0].square() * 1e-3

    found = bp.prove_maximum(terms, [at], [-1], [1], -np.inf)
    assert not found.exists


def test_a_jump_of_a_power():
    """-1 at p = 0, and close to 0 for every p just above it."""

    def terms(p):
        return -en.power(np.array([0.0]), p[0]) - 1e-8 * p[0]

    found = bp.prove_maximum(terms, [1e-3], [0.0], [1.0], -np.inf)
    assert not found.exists
