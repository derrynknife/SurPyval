"""A user's own class of additive hazards regression, with a hazard of its own:
nothing is said of it by a theorem that is about SurPyval's."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.regression import AdditiveHazardsFitter
from surpyval.utils.no_maximum import NoFiniteMaximumError

LAWS = (
    "Weibull",
    "LogNormal",
    "LogLogistic",
    "Gamma",
    "Normal",
    "Gumbel",
    "Logistic",
    "Gompertz",
    "Exponential",
    "Rayleigh",
)


# (a Gamma is on the ordinary data alone: its search takes a minute to run off)


class Mine(AdditiveHazardsFitter):
    """Each unit has a hazard of 0.02 x more."""

    __module__ = "mine"

    def hf(self, x, Z, *params):
        return super().hf(x, Z, *params) + 0.02 * x

    def Hf(self, x, Z, *params):
        return super().Hf(x, Z, *params) + 0.01 * x**2


X, Z = [4.0, 7, 9, 12, 5, 8, 11, 15], np.repeat([[0.0], [1.0]], 4, axis=0)
FOUR = np.array([[0.0], [1], [0], [1]])

# (ages, covariates, censoring): ours has a best answer on the first, and on
# the next none that a fit stops at; the rest ours refuses
FITTED = {
    "ordinary": (X, Z, None),
    "gathers at the last failure": (X[:4], [[1.0], [1], [1], [0]], None),
}
REFUSED = {
    "one age": ([5.0] * 4, FOUR, None),
    "failures at the end": ([5.0, 5, 8, 8], FOUR, [1, 1, 0, 0]),
    "none failed": ([5.0, 6, 7, 8], FOUR, [1] * 4),
}


def _told_nothing(model):
    assert model.maximum not in ("verified", "local maximum")
    assert model.maximum_gap is None and model.maximum_exists is None
    found = model.maximum_check()
    assert found.status == "not known" and not found.theorem
    assert "class of the user's own" in found.why


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize(
    "name, data",
    [
        (name, data)
        for name in LAWS
        for data in FITTED
        if (name, data) != ("Gamma", "gathers at the last failure")
    ],
)
def test_nothing_is_proven_of_it(name, data, late):
    x, Z, c = FITTED[data]
    fitter = Mine("Mine", getattr(sp, name))
    model = fitter.fit(x, Z, c=c, tl=[1.0] * len(x) if late else None)
    _told_nothing(model)


@pytest.mark.parametrize("data", REFUSED)
@pytest.mark.parametrize("name", [law for law in LAWS if law != "Gamma"])
def test_what_ours_refuses_is_fitted_with_a_warning(name, data):
    x, Z, c = REFUSED[data]
    law = getattr(sp, name)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sp.AH(law).fit(x, Z, c=c)
        refused = False
    except NoFiniteMaximumError:
        refused = True
    assert refused or name in ("Exponential", "Rayleigh")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = Mine("Mine", law).fit(x, Z, c=c)
    said = " ".join(str(w.message) for w in caught)
    assert ("Whether Mine, a model of your own" in said) is refused
    assert "no highest point" not in said
    _told_nothing(model)


def test_a_law_with_an_end_starts_from_ages_inside_it():
    x = [10 / 11] * 4
    with pytest.warns(UserWarning, match="Whether Mine, a model of your own"):
        model = Mine("Mine", sp.Beta).fit(x, FOUR)
    _told_nothing(model)


def test_without_a_start_the_refusal_is_of_the_data_given():
    # (ours too is refused in these words)
    said = []
    for fitter in (sp.AH(sp.GeneralizedGamma), Mine("M", sp.GeneralizedGamma)):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(NoFiniteMaximumError) as told:
                fitter.fit([5.0] * 4, FOUR)
        said.append(str(told.value))
    assert said[0] == said[1] and "with 3 failures" not in said[1]
