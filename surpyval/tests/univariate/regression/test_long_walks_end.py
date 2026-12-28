"""What is asked of an answer that is not verified takes no more looks at the
likelihood than it needs."""

import autograd.numpy as anp
import numpy as np

import surpyval as sp
from surpyval.univariate.regression import _baseline_profile, _fit_skeleton


def bowl(looks):
    def fun(x):
        looks.append(1)
        return (anp.log(x[0]) - 2.0) ** 2 + (x[1] - x[0]) ** 2

    return fun


def test_a_walk_ends_at_its_most_looks(monkeypatch):
    looks = []
    whole = _baseline_profile.walk_profile(bowl(looks), [1.0, 1.0], 0, (0,))
    assert whole.kind == "interior"
    np.testing.assert_allclose(whole.res.x[0], np.exp(2.0), rtol=1e-4)
    took = len(looks)
    for most, said in ((took, True), (took - 1, False), (20, False)):
        monkeypatch.setattr(_baseline_profile, "MOST_LOOKS", most)
        looks.clear()
        found = _baseline_profile.walk_profile(
            bowl(looks), [1.0, 1.0], 0, (0,)
        )
        assert (found is not None) is said
        assert len(looks) <= most


def test_what_runs_off_at_a_point_is_asked_once(monkeypatch):
    """With covariates far from 0 the answer was judged when it was found, and
    again at the end: 80 of the 126 seconds of a LogLogisticPH."""
    asked = []
    whole = _fit_skeleton.runaways_in_units

    def counted(fun, x, positions, start, *args):
        asked.append((np.asarray(x).tobytes(), np.asarray(start).tobytes()))
        return whole(fun, x, positions, start, *args)

    monkeypatch.setattr(_fit_skeleton, "runaways_in_units", counted)
    x = np.array([4.0, 1.6, 1.0, 8.0, 1.0, 0.6, 5.3, 6.4])
    Z = np.array([281.0, 289.0, 356.0, 280.0, 290.0, 324.0, 315.0, 332.0])
    sp.PH(sp.LogNormal).fit(
        x, Z=Z[:, None], c=[0, 1, 1, 0, 0, 0, 0, 1], tl=x / 2, tr=1.6 * x
    )
    assert asked and len(set(asked)) == len(asked)
