"""A process of the user's own is not refused by what is proven of ours, and
its fit is not silent where ours has none (#2360)."""

import warnings

import numpy as np
import pytest

import surpyval as sp
import surpyval.recurrent as rec
from surpyval.recurrent.parametric._ours_behind import process_behind

FUNCTIONS = ("cif", "iif", "log_iif")

#: Failures that come ever sooner one after the other, watched to 100.
RISING = {
    "x": [19.0, 41, 52, 60, 66, 75, 79, 88, 90, 94, 97, 99, 100],
    "c": [0] * 12 + [1],
}
AT_THE_END = {"x": [100.0] * 3, "c": [0] * 3}


def _halved(process, made):
    """``process`` with its first parameter measured in twos."""

    def of(name):
        return lambda x, a, *p: getattr(process, name)(x, 2 * a, *p)

    functions = {name: of(name) for name in FUNCTIONS}
    if made == "object":
        own = object.__new__(type(process))
        vars(own).update(vars(process))
        for name, function in functions.items():
            setattr(own, name, function)
        return own
    methods = {
        name: (lambda f: lambda self, x, *p: f(x, *p))(function)
        for name, function in functions.items()
    }
    return type("Mine", (type(process),), {"__module__": "mine", **methods})()


def _fitted(process, **data):
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        model = process.fit(**data)
    return model, " ".join(str(w.message) for w in said)


@pytest.mark.parametrize("made", ["class", "object"])
@pytest.mark.parametrize(
    "name",
    ["GoelOkumoto", "MusaOkumoto", "RayleighDefects", "YamadaDelayedS"],
)
def test_a_search_that_ran_off_is_told(name, made):
    ours = getattr(rec, name)
    with pytest.raises(ValueError, match="no reliability growth"):
        ours.fit(**RISING)
    model, said = _fitted(_halved(ours, made), **RISING)
    assert model.maximum == "no finite maximum"
    assert f"a limit of SurPyval's {ours.name}" in said


@pytest.mark.parametrize("name", ["CrowAMSAA", "Duane", "CoxLewis"])
@pytest.mark.parametrize("how", ["MLE", "MSE"])
def test_data_that_ours_refuses_are_told(name, how):
    ours = getattr(rec, name)
    with pytest.raises(ValueError):
        ours.fit(**AT_THE_END, how=how)
    model, said = _fitted(_halved(ours, "class"), **AT_THE_END, how=how)
    assert model.maximum not in ("verified", "local maximum")
    assert f"With SurPyval's {ours.name} the fit is refused" in said


def test_least_squares_no_closer_than_the_limit_is_told():
    ours = rec.GoelOkumoto
    with pytest.raises(ValueError, match="by least squares"):
        ours.fit(**RISING, how="MSE")
    _, said = _fitted(_halved(ours, "class"), **RISING, how="MSE")
    assert "no closer to the mean cumulative function" in said


def test_a_fit_that_is_well_has_no_warning():
    slowing = {"x": [1.0, 3, 6, 10, 17, 28, 45, 100], "c": [0] * 7 + [1]}
    for name in ("GoelOkumoto", "CrowAMSAA", "CoxLewis"):
        ours = getattr(rec, name)
        model, said = _fitted(_halved(ours, "class"), **slowing)
        assert not said and model.maximum == "not proven"
        best = ours.fit(**slowing).neg_ll()
        assert model.neg_ll() == pytest.approx(best, abs=1e-6)


def test_what_is_behind():
    assert process_behind(rec.CrowAMSAA) is None
    own = _halved(rec.CrowAMSAA, "class")
    assert type(process_behind(own)) is type(rec.CrowAMSAA)


@pytest.mark.parametrize(
    "fitter", [rec.GeneralizedRenewal, rec.ARA], ids=["q", "rho"]
)
def test_a_constant_hazard_of_ones_own_says_nothing_of_a_repair(fitter):
    kind = type(sp.Exponential)

    class Mine(kind):
        __module__ = "mine"

        def Hf(self, x, rate):
            return 2 * rate * x

    class Rising(kind):
        __module__ = "mine"

        def Hf(self, x, rate):
            return (rate * x) ** 2

    x, said = np.array([3.0, 7, 12, 14, 19, 25]), []
    for law in (Mine("Mine"), Rising("Rising")):
        said.append(
            "does not depend on age" in _fitted(fitter, x=x, dist=law)[1]
        )
    assert said == [True, False]
