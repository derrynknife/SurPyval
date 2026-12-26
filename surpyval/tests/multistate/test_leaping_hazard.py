"""A transition whose hazard goes from almost 0 to past the largest float
within an instant. A refit of the bootstrap can be one, where nearly every
such move of its resample comes at the same time. On the reset clock the
moves are counted all the same; on the forward clock no one can be in the
state after the instant, and the prediction is ``nan`` with a warning."""

import warnings
from dataclasses import replace

import numpy as np
import pytest

from surpyval.multistate import ParametricMultiStateRegression, _bounds

LEAP = ("ill", "healthy")
Z = [[0.0]]


@pytest.fixture(scope="module", params=["reset", "forward"])
def model(request):
    rng = np.random.default_rng(4)
    rows = []
    for unit in range(60):
        here, now = "healthy", 0.0
        for _ in range(6):
            stay = rng.weibull(1.5) * (8 if here == "healthy" else 3)
            if here == "healthy":
                to = "ill" if rng.random() < 0.7 else "dead"
            else:
                to = "healthy" if rng.random() < 0.6 else "dead"
            rows.append((now, now + stay, to, here, unit % 2))
            here, now = to, now + stay
            if here == "dead":
                break
    tl, x, e, state, z = (np.array(c) for c in zip(*rows))
    reset = request.param == "reset"
    kwargs = {"clock": "reset"} if reset else {"tl": tl}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ParametricMultiStateRegression.fit(
            x - tl if reset else x, z[:, None], e, state, **kwargs
        )


def with_leap(model, at, shape=1e4):
    """``model`` with the move ``LEAP`` at the time ``at`` for everyone
    with a covariate of 0 (a Weibull of that ``shape``)."""
    out = _bounds.at_models(model, model)
    out.models[LEAP] = out.models[LEAP].with_params([at, shape, -2.58e5])
    return out


# At 0.0045 the leap is in the first cell of the solver's grid, at 1.7 in a
# later one. No node of the quadrature sees it: the moves back to "healthy"
# went to "dead" (0.40 of the units by the time 1, for 0.015).
@pytest.mark.parametrize("at, atol", [(0.0045, 2e-5), (1.7, 2e-3)])
def test_reset_clock_counts_the_moves_of_a_leap(model, at, atol):
    if model.clock != "reset":
        pytest.skip("the reset clock's solver")
    x = [1.0, 3.0, 20.0]
    with warnings.catch_warnings():
        # (that it is good to 5e-6 and not to 1e-7 is said)
        warnings.filterwarnings("ignore", "The semi-Markov occupation")
        warnings.filterwarnings("error", category=RuntimeWarning)
        leap = with_leap(model, at)
        got = [leap.occupancy(x, Z, s) for s in leap.states]
        stay = [leap.length_of_stay(x, Z, s) for s in leap.states]
        # a Weibull the quadrature resolves, its moves over 1% of the time
        near = with_leap(model, at, 300.0)
        want = [near.occupancy(x, Z, s) for s in near.states]
    np.testing.assert_allclose(got, want, atol=atol)
    np.testing.assert_allclose(np.sum(got, axis=0), 1.0, atol=1e-9)
    np.testing.assert_allclose(np.sum(stay, axis=0), x, rtol=1e-9)


def test_forward_clock_past_a_leap_is_nan_and_said(model):
    if model.clock != "forward":
        pytest.skip("the forward clock's solver")
    leap = with_leap(model, 1.7)
    with pytest.warns(RuntimeWarning, match="could not be worked out") as w:
        got = leap.length_of_stay([1.0, 20.0], Z, "ill")
    assert np.isfinite(got[0]) and np.isnan(got[1])
    assert {q.filename for q in w} == {__file__}
    assert not any("additive" in str(q.message) for q in w)


@pytest.mark.parametrize(
    "name, method",
    [
        ("cb", "bootstrap"),
        ("length_of_stay_cb", "bootstrap"),
        ("length_of_stay_cb", "bca"),
    ],
)
def test_a_refit_without_a_value_is_left_out_and_counted(
    model, monkeypatch, name, method
):
    if model.clock != "forward":
        pytest.skip("the forward clock's solver")
    found = _bounds.refits(model, 12, 0)
    leap = with_leap(model, 1.7)
    kept = model.__dict__["_boot_refits"]

    def bound(fits):
        monkeypatch.setitem(kept, (12, 0), replace(found, fits=fits))
        return getattr(model, name)(
            [4.0, 20.0], Z, "ill", method=method, n_boot=12, random_state=0
        )

    fits = list(found.fits)
    with pytest.warns(UserWarning, match="2 of the 12 bootstrap refits"):
        got = bound([_bounds.Refit(leap, "verified")] * 2 + fits[2:])
    assert np.all(np.isfinite(got))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.testing.assert_allclose(got, bound(fits[2:]), rtol=1e-12)
