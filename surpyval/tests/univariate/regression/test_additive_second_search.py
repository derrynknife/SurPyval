"""Additive hazards fits whose search stopped on its way: a second one from
there has its steps in the units of that place."""

import warnings

import pytest

import surpyval as sp
from surpyval.univariate.regression._fit_skeleton import SearchVerdict
from surpyval.univariate.regression.additive_hazards import (
    additive_hazards_fitter as additive,
)

#: Six units with two covariates, seen in windows, on a Rayleigh.
WINDOWS = {
    "x": [7.102, 24.45, 56.159, 51.74, 36.388, 1.817],
    "c": [0, 0, 1, 0, 0, 0],
    "Z": [
        [1.72, 1.99],
        [0.08, 0.53],
        [0.03, 0.86],
        [1.22, 1.96],
        [0.96, 0.81],
        [1.68, 0.26],
    ],
    "tl": [2.4106, 15.5983, 37.8691, 42.3781, 13.6986, 0.0419],
    "tr": [12.391, 30.912, 67.264, 125.489, 102.526, 4.688],
}

#: Units with a coefficient held, on a Weibull.
HELD = {
    "x": [1.907, 51.299, 25.301, 4.685, 57.069, 72.73],
    "c": [0, 0, 1, 1, 0, 0],
    "Z": [
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ],
    "tl": [1.7426, 19.2085, 12.9948, 3.1539, 13.0407, 7.6951],
    "fixed": {"coef_0": 0.007},
}


def test_a_search_that_stopped_on_its_way_is_made_again():
    # It ended 0.034 lower, "unverified", with a scale of 116: the second
    # search comes to a maximum on the boundary of the model's support.
    with pytest.warns(UserWarning, match="ended on the boundary") as said:
        model = sp.AH(sp.Rayleigh).fit(**WINDOWS)
    assert len(said) == 1
    assert model.maximum == "not proven" and model.held_at == 37.8691
    assert model.neg_ll() == pytest.approx(14.675868, abs=1e-5)
    assert model.params[0] == pytest.approx(43.4409, rel=1e-3)


def test_a_search_that_lost_the_baseline_is_made_again():
    # It ended 5.1 lower, with a scale of 5e-311
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.AH(sp.Weibull).fit(**HELD)
    assert model.maximum == "local maximum"
    assert model.neg_ll() == pytest.approx(10.348384, abs=1e-5)


#: Units on a Rayleigh for which a polish uses up its steps.
LEVEL = {
    "x": [30.385, 97.722, 10.28, 1.579, 462.738, 1.65, 162.683, 11.91],
    "c": [0, 0, 1, 0, 1, 1, 0, 0],
    "Z": [[1.0], [0.0], [1.0], [1.0], [1.0], [1.0], [0.0], [1.0]],
    "tl": [3.0943, 13.9886, 0.5674, 0.8925, 223.4917, 0.6216, 31.0629, 2.2117],
    "tr": [97.83, 339.979, 24.543, 3.536, 1760.22, 3.191, 233.588, 28.599],
}


def test_a_polish_after_one_that_used_up_its_steps_is_short(monkeypatch):
    # On a likelihood that is level in a parameter each took all its steps
    # (200 a parameter), one after the other, and none gained anything.
    given, ended = [], []
    polish = additive.verify_or_polish

    def counted(fun, res, *args, steps=None, **kwargs):
        out = polish(fun, res, *args, steps=steps, **kwargs)
        given.append(steps)
        ended.append(out[0].get("message") == additive._USED_UP)
        assert steps is None or out[0].nit <= steps
        return out

    monkeypatch.setattr(additive, "verify_or_polish", counted)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sp.AH(sp.Rayleigh).fit(**LEVEL)
    assert None in given and True in ended
    first = ended.index(True)
    assert set(given[: first + 1]) == {None}
    assert set(given[first + 1 :]) == {additive._LAST_STEPS}


def test_a_short_polish_that_still_rises_is_made_again_in_full(monkeypatch):
    # A fit to 8 units ended 5.7e-5 lower where its short polish was cut off
    # on its way (at a scale of 1e150, so its steps are not the same on every
    # computer: here each short polish is told to have been cut off).
    calls = []
    polish = additive.verify_or_polish

    def cut_off(fun, res, *args, steps=None, **kwargs):
        calls.append((steps, tuple(res.x)))
        if steps is None:
            return polish(fun, res, *args, **kwargs)
        higher = float(res.fun) - 2 * additive._STILL_RISING
        return (
            additive.OptimizeResult(
                x=res.x, fun=higher, message=additive._USED_UP
            ),
            False,
        )

    monkeypatch.setattr(additive, "verify_or_polish", cut_off)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sp.AH(sp.Rayleigh).fit(**LEVEL)
    short = [i for i, (steps, _) in enumerate(calls) if steps is not None]
    assert short
    for i in short:
        assert calls[i + 1] == (None, calls[i][1])


def _named(limit):
    """A verdict that names the first of two parameters, of 3, as running
    off, for the function ``limit``."""

    def fun(p):
        return limit(p[0]) + (p[1] - 0.5 * p[0]) ** 2

    at = additive.np.array([3.0, 1.5])
    res = additive.OptimizeResult(x=at, fun=float(fun(at)))
    verdict = SearchVerdict(res, "no finite maximum", None, [0])
    return additive._if_it_goes_on(
        fun, verdict, [(0, 0)], 1.0, additive.np.ones(2)
    )


def test_a_coefficient_that_runs_off_has_to_go_on():
    # One that the likelihood falls past, by 0.09 at twice its value
    off = _named(lambda b: 0.01 * (b - 3.0) ** 2)
    assert off.maximum == "unverified" and off.runaway == []
    # One that it rises along, with the other's value to be found again
    assert _named(lambda b: additive.np.exp(-b)).runaway == [0]
    # And one at the edge of the model, past which nothing is known
    edge = _named(lambda b: additive.np.where(b > 4.0, additive.np.nan, 0.0))
    assert edge.runaway == [0]
