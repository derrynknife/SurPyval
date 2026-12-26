"""
Transitions out of one state that can happen at the same instant (#1781's
leftover in ``ParametricMultiState``).

The rule is that of the competing-risks models: at one instant the
discrete hazards out of a state add, ``S(t) = S(t-) (1 - sum h_k)``, and
destination k gets ``S(t-) h_k``. So the same data fitted as competing
risks and as one state with several ways out give the same answers. The
product of the transitions' survivals was used before.
"""

import pickle

import numpy as np
import pytest

from surpyval import DiscreteWeibull, Geometric, Weibull
from surpyval.multistate import ParametricMultiState
from surpyval.univariate.competing_risks import ParametricCompetingRisks

T = np.array([0.5, 1.0, 1.5, 2.0, 5.0, 12.0])


def spells(size=400):
    rng = np.random.default_rng(1)
    x = rng.geometric(0.3, size).astype(float)
    e = rng.choice(["a", "b"], size)
    return x, e


def fitted(x, e, dist=Geometric, **kwargs):
    state = np.array(["ok"] * len(x))
    return ParametricMultiState.fit(x=x, e=e, state=state, dist=dist, **kwargs)


@pytest.mark.parametrize("dist", [Geometric, DiscreteWeibull])
def test_one_state_to_many_is_competing_risks(dist):
    x, e = spells()
    states = fitted(x, e, dist)
    causes = ParametricCompetingRisks.fit(x, e, dist=dist)
    np.testing.assert_allclose(
        states.occupancy(T, "ok", from_state="ok"), causes.sf(T), rtol=1e-12
    )
    for k in "ab":
        np.testing.assert_allclose(
            states.occupancy(T, k, from_state="ok"),
            causes.cif(T, k),
            rtol=1e-12,
            atol=1e-15,
        )
        # the expected time in a destination is the time lost to the cause
        np.testing.assert_allclose(
            states.length_of_stay([5.0], k, from_state="ok"),
            causes.rmtl(k, 5.0)["rmtl"],
            rtol=1e-10,
        )
    lr = {"method": "lr"}
    np.testing.assert_allclose(
        states.cb([2.0], "a", from_state="ok", **lr),
        causes.cb([2.0], event="a", **lr),
        rtol=1e-6,
    )


def test_bounds_and_saving():
    x, e = spells(200)
    model = fitted(x, e)
    here = model.occupancy(2.0, "a", from_state="ok")
    for method in ("wald", "bootstrap"):
        kwargs = {"method": method, "from_state": "ok"}
        if method == "bootstrap":
            kwargs.update(n_boot=60, random_state=1)
        lower, upper = np.ravel(model.cb(2.0, "a", **kwargs))
        assert lower < here < upper
    for other in (
        pickle.loads(pickle.dumps(model)),
        ParametricMultiState.from_dict(model.to_dict()),
    ):
        np.testing.assert_array_equal(
            other.occupancy(T, "a", from_state="ok"),
            model.occupancy(T, "a", from_state="ok"),
        )


def test_counts_beside_a_time():
    rng = np.random.default_rng(1)
    a = rng.geometric(0.2, 600).astype(float)
    b = rng.geometric(0.1, 600).astype(float)
    w = np.ceil(rng.weibull(2.0, 600) * 6)
    x = np.minimum(np.minimum(a, b), w)
    e = np.where(a <= np.minimum(b, w), "a", np.where(b <= w, "b", "w"))
    dist = {("ok", "a"): Geometric, ("ok", "b"): Geometric}
    dist[("ok", "w")] = Weibull
    states = fitted(x, e, dist)
    causes = ParametricCompetingRisks.from_fitted(
        {k: states.models[("ok", k)] for k in "abw"}
    )
    t = np.array([0.5, 1.0, 2.5, 4.0, 9.0])
    np.testing.assert_allclose(
        states.occupancy(t, "ok", from_state="ok"), causes.sf(t), rtol=1e-10
    )
    for k in "abw":
        np.testing.assert_allclose(
            states.occupancy(t, k, from_state="ok"),
            causes.cif(t, k),
            rtol=1e-10,
            atol=1e-14,
        )


def test_the_reset_clock_refuses_transitions_on_counts():
    x, e = spells(100)
    model = fitted(x, e, clock="reset")
    with pytest.raises(ValueError, match="Fit with clock='forward'"):
        model.occupancy(2.0, "ok", from_state="ok")
    with pytest.raises(ValueError, match="DiscreteTimeMultiState"):
        model.transition_probabilities(2.0)
