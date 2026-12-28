"""A likelihood-ratio search of a joint frailty model that ends at the bottom
of the doubles."""

import numpy as np
import pytest

from surpyval.recurrent import JointFrailty

# Twelve units watched from an age on: their entry, their events, and the end
# of their watch with whether that is the terminal event
UNITS = [
    (3.01, [5.14, 5.90], 15.17, False),
    (0.80, [3.57], 4.00, True),
    (3.91, [14.70, 16.11, 17.31], 17.99, False),
    (3.36, [4.06], 12.57, False),
    (1.61, [4.47], 9.92, True),
    (0.92, [5.39, 11.80, 15.10, 15.96], 16.32, False),
    (4.58, [7.71], 9.23, False),
    (4.28, [], 12.76, False),
    (2.37, [], 4.73, True),
    (
        2.82,
        # fmt: off
        [2.94, 4.53, 5.76, 10.97, 11.98, 12.47, 13.19, 13.42, 13.68, 14.10],
        # fmt: on
        16.11,
        True,
    ),
    (5.05, [6.47, 7.19], 10.43, True),
    (1.42, [2.31], 6.44, True),
]


@pytest.mark.slow
def test_an_end_reached_with_a_scale_at_the_smallest_double_is_open():
    # The profile of the terminal shape rises to about 3.7 as it falls to 0,
    # under the critical value of 3.84, with a terminal scale below 1e-304 on
    # the way. The search held it at 2.23e-308, a hair above the smallest
    # normal double, and read a crossing at 0.0095, with no word that it is
    # none.
    x, i, c, terminal, tl = [], [], [], [], []
    for unit, (entry, events, end, died) in enumerate(UNITS):
        x += [*events, end]
        i += [unit] * (len(events) + 1)
        c += [0] * len(events) + [1]
        terminal += [False] * len(events) + [died]
        tl += [entry] * (len(events) + 1)
    model = JointFrailty.fit(x, i=i, c=c, terminal=terminal, tl=tl)
    with pytest.warns(RuntimeWarning, match="at the smallest double"):
        lower = model.param_cb(
            "terminal_shape", method="lr", bound="lower", alpha_ci=0.025
        )
    np.testing.assert_array_equal(lower, [0.0])
