"""What ``maximum_check()`` and ``solution`` say of a model read back from a
dictionary, a copy or a pickle: with its data, what they said of the fit."""

import copy
import json
import pickle
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests._helpers import a_law_of_ones_own

INF = np.inf
X = np.array([4.0, 7.0, 9.0, 12.0, 15.0, 18.5, 21.0, 26.0])
C = np.array([0, 0, 1, 0, 0, 1, 0, 1])
LATE = [0, 2, 2, 3, 5, 0, 9, 11]
ZEROS = {"x": np.r_[X, 0, 0], "c": np.r_[C, 0, 0], "zi": True}
DATA = {
    "failures": {"x": X},
    "censored": {"x": X, "c": C},
    "late": {"x": X, "c": C, "tl": LATE},
    "windows": {"x": X, "tr": X * 1.5},
    "zeros": ZEROS,
    "late zeros": {**ZEROS, "tl": np.r_[LATE, -INF, -INF]},
    "offset": {"x": X, "c": C, "offset": True},
    "held": {"x": X, "c": C},
}
#: Every law with a direct solution on some data, and one that is searched for
LAWS = [
    *("Weibull", "Gumbel", "GumbelLEV", "Gompertz", "Gamma", "Normal"),
    *("LogNormal", "Logistic"),
]
HOWS = {
    "MLE": ["failures", "censored", "late", "windows", "zeros", "late zeros"],
    "MPS": ["failures", "censored", "offset", "held"],
    "MSE": ["censored"],
    "MOM": ["failures"],
}


def _fit(law, how, data):
    fitter = getattr(sp, law)
    given = dict(DATA[data], how=how)
    if data == "held":
        name = fitter.parameter_names[1]
        given["fixed"] = {name: float(fitter.fit(X, C).params[1])}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return fitter.fit(**given)
        except ValueError as refused:
            pytest.skip(f"{law} is not fitted so: {str(refused)[:60]}")


def _says(model):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check = model.maximum_check()
        # (the gap can be worked out again from data read back)
        return (
            check.status,
            check.theorem,
            check.exists_theorem,
            check.why,
            model.maximum_exists,
            str(model.solution),
        )


def _saved(model, with_data=True):
    return json.loads(json.dumps(model.to_dict(with_data=with_data)))


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize(
    "how, data", [(how, data) for how in HOWS for data in HOWS[how]]
)
def test_a_model_read_back_says_what_the_fit_said(law, how, data):
    model = _fit(law, how, data)
    fitted = _says(model)
    again = sp.from_dict(_saved(model))
    assert _says(again) == fitted
    assert _says(sp.from_dict(_saved(again))) == fitted
    assert _says(copy.deepcopy(model)) == fitted
    assert _says(copy.copy(again)) == fitted
    assert _says(pickle.loads(pickle.dumps(model))) == fitted


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("how", HOWS)
def test_a_dictionary_that_does_not_say_how_it_was_fitted(law, how):
    # (0.36 wrote no "found". No answer says that there is no proof)
    model = _fit(law, how, HOWS[how][0])
    for with_data in (True, False):
        saved = _saved(model, with_data)
        assert saved.pop("found")["optimizer"] == model.optimizer
        old = sp.from_dict(saved)
        assert "found" not in old.to_dict()
        check = old.maximum_check()
        assert "argued" not in str(check) + str(old.solution)
        assert check.status in (model.maximum_check().status, "exists") or (
            check.status == "not known"
        )


def test_without_the_data_no_theorem_is_named():
    model = sp.Gamma.fit(X, C)
    assert "gamma_direct" in model.maximum_check().theorem
    check = sp.from_dict(_saved(model, with_data=False)).maximum_check()
    assert check.status == "proven"
    assert "saved without its data" in check.theorem


def test_the_mismatch_of_a_fit_by_moments_is_kept():
    model = sp.Weibull.fit(X, how="MOM")
    found = model.to_dict()["found"]
    assert found["mismatch"] == model.res.fun and found["settled"] is True
    gap = sp.from_dict(_saved(model)).maximum_check().gap
    assert gap == model.maximum_check().gap


def test_a_model_from_parameters_was_not_found():
    assert "found" not in sp.Weibull.from_params([10, 2]).to_dict()


def test_an_older_dictionary_does_not_say_that_there_is_a_proof():
    # (none is written for a fit with a parameter held)
    model = sp.Weibull.fit(X, C, fixed={"alpha": 15.0})
    assert "argued" in str(model.maximum_check())
    saved = _saved(model)
    assert "argued" in str(sp.from_dict(saved).maximum_check())
    del saved["found"]
    old = sp.from_dict(saved)
    said = "does not say by what proof, or whether one is written"
    assert said in str(old.maximum_check()) and said in str(old.solution)


@pytest.mark.parametrize("found", ["direct", ["direct"], 3, {}, None])
def test_a_found_that_says_nothing_is_that_of_an_older_version(found):
    saved = _saved(sp.Gamma.fit(X))
    older = {k: v for k, v in saved.items() if k != "found"}
    again = sp.from_dict({**saved, "found": found})
    assert _says(again) == _says(sp.from_dict(older))


def test_a_law_of_the_users_is_not_taken_for_the_package_s():
    model = a_law_of_ones_own(sp.Weibull, "Weibull").fit(X)
    fitted = _says(model)
    assert fitted[0] == "not known" and "of the user's own" in fitted[3]
    # (its functions are not in what is saved: it is not read back as ours)
    with pytest.raises(ValueError, match="distribution of your own"):
        sp.from_dict(_saved(model))
