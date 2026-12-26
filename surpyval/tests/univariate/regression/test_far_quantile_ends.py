"""Two upper ends of a truncated ``WeibullPH``'s median far from the lives.

Against refits of the likelihood written out from its definition: the
deviance is 3.8415 at each. Past the first the region has a gap and goes on
without end beyond it; the bound is where it first ends.
"""

import numpy as np
import pytest

import surpyval as sp

A_GAP = (
    [3.9905, 3.9784, 7.4271, 4.4712, 5.5573, 2.3988, 3.5133, 5.0621, 1.7826,
     2.8114, 1.0378],
    [-0.652, 0.659, -0.623, 0.242, 0.317, 2.253, -0.33, 1.483, -0.892, -0.344,
     0.985],
    None,
    [9.857, 6.259, 9.23, 6.863, 9.905, 9.574, 8.229, 7.001, 5.343, 9.635,
     9.579],
)  # fmt: skip
FAR = (
    [5.5086, 2.3424, 3.9955, 6.9499, 5.7135, 4.8604, 5.0462, 5.7092, 4.1857,
     3.7417, 4.5199],
    [-0.802, 1.136, 0.749, 0.203, -1.048, 0.225, -1.998, 0.044, 0.962, -0.607,
     0.189],
    [2.061, 1.634, 1.74, 1.57, 3.225, 1.794, 3.2, 0.058, 1.472, 0.428, 3.194],
    [5.715, 4.272, 9.845, 6.958, 5.899, 8.794, 7.042, 9.599, 9.706, 8.153,
     5.164],
)  # fmt: skip


@pytest.mark.parametrize(
    "units, end", [(A_GAP, 331.822), (FAR, 182.905)], ids=["a gap", "far"]
)
def test_a_far_upper_end_of_a_median(units, end):
    x, z, tl, tr = units
    model = sp.WeibullPH.fit(x, np.c_[z], tl=tl, tr=tr)
    upper = np.ravel(model.quantile_cb(0.5, [0.0], method="lr"))[1]
    assert upper == pytest.approx(end, rel=1e-5)
