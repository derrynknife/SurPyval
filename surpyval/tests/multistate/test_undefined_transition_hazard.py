"""What a multi-state model says where a transition's hazard is not
defined (#1981).

An additive hazard ``h_0(t) + beta'Z`` with a baseline that starts at 0
(a Weibull's or a Gamma's of shape above 1) is negative near 0 at every
covariate row with ``beta'Z < 0``. The error blamed the start of the
prediction, and at fit time named an argument a fit does not take.

A prediction for such a row is ``nan`` with one warning where the model is
not a distribution, as a single additive hazards model's is, and the number
elsewhere. Along a covariate path, and in a panel fit, it is still refused."""

import re
import warnings

import numpy as np
import pytest
from scipy.integrate import quad

import surpyval as sp
from surpyval import CovariatePath
from surpyval.multistate import (
    ParametricMultiStateRegression,
    ParametricPanelMultiStateRegression,
    TransitionMatrix,
)
from surpyval.multistate._forward import _checked
from surpyval.multistate._hazards import TransitionHazards
from surpyval.tests.multistate.test_parametric_panel_cycles import (
    TM,
    _markov_visits,
)

NEGATIVE = (
    r"^The additive hazard h_0\(t\) \+ beta'Z of the transition a -> b, or "
    r"its integral, is negative at {} for these covariates: the transition "
    r"is not a distribution there, so the transition probabilities cannot be "
    r"found\. Query covariates for which it is not negative, {}or fit that "
    r"transition with a proportional hazards model \(WeibullPH\), which has "
    r"no such limit\.$"
)
LATER = r"predict from a start 's' past the times where it is, "


def _quiet(f, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*args, **kwargs)


def _competing(clock, hazard=None):
    """Two causes; a covariate of 1 delays the first, so its additive
    coefficient is negative."""
    rng = np.random.default_rng(4)
    n = 300
    Z = rng.integers(0, 2, n).astype(float)
    t1 = 10 * rng.weibull(2.0, n) * np.where(Z == 1, 1.6, 1.0)
    t2 = 25 * rng.weibull(1.2, n)
    x = np.minimum(np.minimum(t1, t2), 15.0)
    e = np.full(n, None, dtype=object)
    e[(t1 <= t2) & (x < 15.0)] = "b"
    e[(t1 > t2) & (x < 15.0)] = "c"
    return _quiet(
        ParametricMultiStateRegression.fit,
        x,
        Z[:, None],
        e,
        np.repeat("a", n),
        i=np.arange(n),
        transitions=TransitionMatrix([("a", "b"), ("a", "c")]),
        model={("a", "b"): hazard or sp.WeibullAH, ("a", "c"): sp.WeibullPH},
        clock=clock,
    )


@pytest.fixture(scope="module")
def forward():
    return _competing("forward")


@pytest.fixture(scope="module")
def reset():
    return _competing("reset")


SAID = (
    r"^The additive hazard h_0\(t\) \+ beta'Z of 'a -> b', or its integral, "
    r"is negative for these covariates at or before {} of the {} queried "
    r"times, .* the values there are nan, .*Query covariates or times for "
    r"which it is not negative, {}or fit a proportional hazards model "
    r"\(WeibullPH\), which has no such limit\.$"
)


def _negative_until(model):
    """The time at which the hazard of a -> b for ``Z = 1`` reaches 0."""
    scale, shape, beta = model.models["a", "b"].params
    assert shape > 1 and beta < 0
    return scale * (-beta * scale / shape) ** (1 / (shape - 1))


@pytest.mark.parametrize("clock", ["forward", "reset"])
@pytest.mark.parametrize(
    "ask",
    [
        lambda m, t: m.transition_probabilities(t, [1])[:, 0, 1],
        lambda m, t: m.occupancy(t, [1], "b"),
        lambda m, t: m.cb(t, [1], "b", method="wald")[:, 0],
        lambda m, t: m.cb(
            t, [1], "b", method="bootstrap", n_boot=3, random_state=1
        )[:, 0],
    ],
    ids=["probabilities", "occupancy", "wald", "bootstrap"],
)
def test_a_time_of_a_negative_additive_hazard_is_nan(clock, ask, request):
    model = request.getfixturevalue(clock)
    t = _negative_until(model)
    later = "" if clock == "reset" else LATER
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        found = ask(model, [0.5 * t, 5.0])
    assert np.isnan(found[0]) and 0 < found[1] < 1
    said = [str(w.message) for w in caught if "h_0(t)" in str(w.message)]
    assert len(said) == 1
    assert re.match(SAID.format(1, 2, later), said[0])


def test_past_it_the_probability_is_the_integral(forward):
    """Of the density of the move, from 0 through the time that the hazard
    is negative."""
    a, b, beta = forward.models["a", "b"].params
    c, d, gamma = forward.models["a", "c"].params

    def density(t):
        H = (t / a) ** b + beta * t + np.exp(gamma) * (t / c) ** d
        return np.exp(-H) * (b / a * (t / a) ** (b - 1) + beta)

    found = forward.occupancy(5.0, [1], "b")
    assert found == pytest.approx(quad(density, 0, 5)[0], abs=1e-7)


def test_a_length_of_stay_over_it_is_nan(forward, reset):
    # (the expected time is an integral over every time until then)
    for model in (forward, reset):
        later = "" if model is reset else LATER
        with pytest.warns(RuntimeWarning, match=SAID.format(1, 1, later)):
            assert np.isnan(model.length_of_stay(5.0, [1], "a"))


def test_each_thing_the_warning_advises_serves(forward):
    # (a row where the hazard is not negative, a later start, and the
    # proportional hazards model at the same row)
    for model, z, s in (
        (forward, [0], None),
        (forward, [1], 3.0),
        (_competing("forward", sp.WeibullPH), [1], None),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            P = model.transition_probabilities(5.0, z, s=s)
        assert np.all(P >= 0)
        assert P.sum(axis=1) == pytest.approx(1.0)


def test_on_the_reset_clock_a_later_start_does_not_serve(reset):
    # The time in a state starts again at 0 in every state
    with pytest.warns(RuntimeWarning, match=SAID.format(1, 1, "")):
        stay = reset.length_of_stay(5.0, [1], "a", s=3.0, from_state="a")
    assert np.isnan(stay)


def test_along_a_covariate_path(forward):
    path = CovariatePath.from_points([0, 4, 5, 9], [[1], [1], [0], [0]])
    match = NEGATIVE.format(r"t = [\d.]+", LATER)
    with pytest.raises(ValueError, match=match):
        _quiet(forward.transition_probabilities, 5.0, path)


FITTING = (
    r"^The additive hazard h_0\(t\) \+ beta'Z of the transition {}, or its "
    r"integral, is negative at t = [\d.e+-]+ for a covariate row of the data, "
    r"at parameters tried: the transition is not a distribution there, so the "
    r"likelihood cannot be found\. Fit that transition with a proportional "
    r"hazards model \({}\), which has no such limit\.$"
)


def test_a_panel_fit_names_nothing_a_fit_does_not_take():
    visits = {k: np.asarray(v) for k, v in _markov_visits(40, 7).items()}
    unit = np.unique(visits["i"], return_inverse=True)[1]
    Z = np.random.default_rng(1).integers(0, 2, unit.max() + 1)[unit]
    models = {pair: sp.ExponentialPH for pair in TM.transitions}
    models["healthy", "ill"] = sp.GammaAH
    match = FITTING.format("healthy -> ill", "GammaPH")
    with pytest.raises(ValueError, match=match):
        _quiet(
            ParametricPanelMultiStateRegression.fit,
            visits["x"],
            Z[:, None],
            visits["s"],
            visits["i"],
            transitions=TM,
            model=models,
        )


def test_a_transition_with_no_additive_hazard_is_named():
    def values(t, rate):
        return np.column_stack([t, np.where(t < 2, np.nan, t)])

    t = np.array([3.0, 1.5, 2.5])
    names = ["a -> b", "b -> c"]
    for fitting, clock_resets, match in (
        (False, False, "NaN\\) at t = 1.5, .*predict from a start 's'"),
        (False, True, "a time in the state of 1.5, .*use distributions"),
        (True, False, "the likelihood cannot be found: use distributions"),
    ):
        H = TransitionHazards(
            values, [None, None], names, fitting, clock_resets
        )
        with pytest.raises(ValueError, match=match) as said:
            _checked(H, t)
        assert "of the transition b -> c is not defined" in str(said.value)
    with pytest.raises(ValueError, match="A transition's cumulative hazard"):
        _checked(values, t)
