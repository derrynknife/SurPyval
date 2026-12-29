"""``maximum_exists`` and ``maximum_check()``: what the table of proofs
(``utils.maximum_check.PROOFS``) makes of a proof that is plugged in."""

import copy
import dataclasses
import inspect
import json
import re
import pickle
import warnings

import autograd.numpy as anp
import numpy as np
import pytest

import surpyval as sp
from surpyval.recurrent import LloydLipow
from surpyval.serialisation import SerialisableMixin
from surpyval.tests.conformance.registry import CASES, fitted
from surpyval.univariate.competing_risks import ParametricCompetingRisks
from surpyval.univariate.parametric import optimised_fit
from surpyval.univariate.parametric._maximum_exists import limit_to_beat
from surpyval.univariate.parametric.distributions.weibull import Weibull_
from surpyval.univariate.parametric.fitters._truncated_maximum import (
    best_limit,
    likelihood_at,
)
from surpyval.univariate.regression._fit_skeleton import LogLinearPhi
from surpyval.univariate.regression.accelerated_life.power import Power_
from surpyval.univariate.regression.proportional_hazards.proportional_hazards_fitter import (  # noqa: E501
    ProportionalHazardsFitter,
)
from surpyval.utils import maximum_check as mc
from surpyval.utils import theorems
from surpyval.utils.aliases import ours_behind
from surpyval.utils.fitter_repr import ToldApart
from surpyval.utils.maximum_check import (
    MEASURES,
    PROOFS,
    MaximumCheck,
    ProofEntry,
)
from surpyval.utils.no_maximum import (
    NoFiniteMaximumError,
    fit_anyway,
    quiet_maximum_warnings,
)

HERE = __name__
X = [4, 7, 9, 12, 15]
# The answers that the functions below give, set by each test
ANSWERS: dict = {}


def exists(model):
    if ANSWERS["spares"] and model.maximum == "verified":
        return None
    return ANSWERS["exists"]


def check(model):
    return ANSWERS["check"]


@pytest.fixture
def plugged(monkeypatch):
    """Plug in answers for a Parametric fit by maximum likelihood; with
    ``spares`` for none that is ``"verified"``."""

    def plug(said=None, slow=None, measures=("likelihood",), spares=False):
        ANSWERS.update(exists=said, check=slow, spares=spares)
        entry = ProofEntry(
            "Parametric",
            f"{HERE}:exists",
            f"{HERE}:check" if slow is not None else None,
            measures,
        )
        # (in place of the package's own for a Parametric)
        rest = [e for e in PROOFS if e.model != "Parametric"]
        monkeypatch.setattr(mc, "PROOFS", (entry, *rest))

    return plug


def not_proven():
    """A fit that passes its checks and has no proof."""
    model = sp.Gompertz.fit(X)
    model.maximum, model.maximum_gap = "not proven", None
    return model


def test_every_entry_of_the_table_can_be_called():
    classes = {case.model_class.rpartition(".")[2] for case in CASES}
    # (the fits to failures and trials by stage are no case of the suite)
    classes.add(type(LloydLipow.fit([5, 3, 1], [9, 9, 9])).__name__)
    for entry in PROOFS:
        assert entry.model in classes, f"{entry.model}: no such fitted model"
        assert set(entry.measures) <= set(MEASURES)
        assert entry.exists or entry.check
        for path in (entry.exists, entry.check):
            if path is not None:
                assert len(inspect.signature(mc._function(path)).parameters)


@pytest.mark.parametrize(
    "said, expected",
    [
        (None, None),
        ((None, "a window"), None),
        (True, True),
        ((True, "it falls at every edge"), True),
        ((False, "it rises to a law"), False),
    ],
)
def test_the_answer_plugged_in_is_the_models(plugged, said, expected):
    plugged(said)
    model = not_proven()
    assert model.maximum_exists is expected
    # and is kept in a saved model, which has no data to ask it of
    saved = json.loads(model.to_json())
    assert ("maximum_exists" in saved) == (expected is not None)
    ANSWERS["exists"] = None
    assert sp.from_dict(saved).maximum_exists is expected


def test_a_proof_is_asked_only_about_its_measure(plugged):
    plugged(True)
    assert not_proven().maximum_exists is True
    spacings = sp.Gompertz.fit(X, how="MPS")
    assert spacings.maximum_exists is None
    plugged(True, measures=("MPS",))
    assert spacings.maximum_exists is True
    assert spacings.maximum_check().measure == "MPS"


def test_two_answers_that_disagree_are_not_passed_on(plugged):
    plugged(True)
    model = not_proven()
    # the label says where the search stopped, and denies nothing
    model.maximum = "no finite maximum"
    assert model.maximum_exists is True
    answer = model.maximum_check()
    assert (answer.status, answer.maximum_exists) == ("exists", True)
    assert "this fit stopped short of it, at the limit" in repr(answer)
    assert "whether the fit is it" not in repr(answer)
    # a fit that has its ceiling, and a proof that there is no best one
    plugged((False, "it rises"))
    with pytest.raises(RuntimeError, match="one of them is wrong"):
        sp.Weibull.fit(X).maximum_check()
    plugged(True, MaximumCheck.none("it rises"))
    with pytest.raises(RuntimeError, match="one of them is wrong"):
        not_proven().maximum_check()


@pytest.mark.parametrize(
    "said, slow, status, known",
    [
        (None, MaximumCheck.proven(1e-9), "proven", True),
        (None, MaximumCheck.proven(1e-9, exists=None), "proven", None),
        (True, MaximumCheck.proven(1e-9, exists=None), "proven", True),
        (None, MaximumCheck.exists("closed"), "exists", True),
        (None, MaximumCheck.beaten([1, 2], 0.3), "beaten", None),
        (True, MaximumCheck.beaten([1, 2], 0.3), "beaten", True),
        (None, MaximumCheck.none("it rises"), "none", False),
        (None, MaximumCheck.not_known("too wide"), "not known", None),
        (True, MaximumCheck.not_known("too wide"), "exists", True),
        ((False, "it rises"), None, "none", False),
        ((False, "it rises"), MaximumCheck.not_known("?"), "none", False),
        ((False, "it rises"), MaximumCheck.none("it rises"), "none", False),
        ((False, "it rises"), MaximumCheck.peak(1e-4), "peak", False),
        ((False, "it rises"), MaximumCheck.beaten([1, 2], 1), "beaten", False),
        (None, MaximumCheck.peak(1e-4), "peak", None),
        (True, MaximumCheck.peak(1e-4), "peak", True),
        (True, None, "exists", True),
        (None, None, "not known", None),
    ],
)
def test_the_check_says_what_the_slow_proof_found(
    plugged, said, slow, status, known
):
    plugged(said, slow)
    answer = not_proven().maximum_check()
    assert (answer.status, answer.maximum_exists) == (status, known)
    assert answer.measure == "likelihood"
    if status in ("exists", "none", "not known"):
        assert answer.why
    if slow is not None and status == slow.status:
        assert (answer.gap, answer.by) == (slow.gap, slow.by)
        assert answer.params == slow.params
    assert "Maximum Check" in repr(answer)


def test_a_fit_proven_when_it_was_made_is_not_proven_again(plugged):
    plugged(None, MaximumCheck.not_known("asked again"))
    model = sp.Weibull.fit(X)
    answer = model.maximum_check()
    assert (answer.status, answer.gap) == ("proven", model.maximum_gap)
    again = sp.from_dict(model.to_dict()).maximum_check()
    assert (again.status, again.gap) == ("proven", model.maximum_gap)


def test_a_model_without_its_data_says_so(plugged):
    plugged(None, MaximumCheck.proven(1e-9))
    answer = sp.from_dict(not_proven().to_dict()).maximum_check()
    assert answer.status == "not known"
    assert "fit it again" in answer.why


@pytest.mark.parametrize(
    "model",
    [
        lambda: sp.Weibull.from_params([10, 2]),
        lambda: sp.NelsonAalen.fit(X),
    ],
)
def test_a_model_with_nothing_to_maximise_refuses(model):
    model = model()
    assert model.maximum_exists is None
    with pytest.raises(ValueError, match="do not come from a fit"):
        model.maximum_check()


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_model_fitted_in_parts_has_what_its_parts_have(plugged):
    x, e = [1, 2, 3, 4, 6, 8], ["a", "b", "a", "b", "a", "b"]
    model = ParametricCompetingRisks.fit(x, e, dist=sp.Weibull)
    assert model.maximum_exists is True
    answer = model.maximum_check()
    assert answer.status == "proven"
    assert answer.gap == pytest.approx(model.maximum_gap)

    part = model.models["b"]
    part.maximum, part.maximum_gap = "not proven", None
    plugged(None)
    assert model.maximum_exists is None
    assert model.maximum_check().status == "not known"
    for said, slow, status in (
        ((False, "it rises"), None, "none"),
        (True, None, "exists"),
        (None, MaximumCheck.beaten([1, 2], 0.3), "beaten"),
        (True, MaximumCheck.proven(1e-9), "proven"),
    ):
        plugged(said, slow, spares=True)
        answer = model.maximum_check()
        assert answer.status == status, answer
        if said is not None:
            truth = said if said is True else False
            assert model.maximum_exists is truth
            assert answer.maximum_exists is truth
    plugged(None, MaximumCheck.beaten([1, 2], 0.3))
    assert model.maximum_check().params == {"b": [1, 2]}


@pytest.mark.parametrize("gap", [-1.0, float("nan"), float("inf")])
def test_a_proof_needs_a_gap(gap):
    with pytest.raises(ValueError, match="gap must be"):
        MaximumCheck.proven(gap)


def test_better_parameters_have_to_be_better():
    with pytest.raises(ValueError, match="by must be above 0"):
        MaximumCheck.beaten([1, 2], 0.0)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_better_parameters_need_not_be_named(plugged):
    """That there are better ones can be shown where they have no name in the
    model's own parameters. It is a claim, so it says on what grounds."""
    with pytest.raises(ValueError, match="why must say"):
        MaximumCheck.beaten(None, 0.3)
    better = MaximumCheck.beaten(None, 0.3, "a law nearby is better")
    model = not_proven()
    for said in (None, True):
        plugged(said, better)
        answer = model.maximum_check()
        assert (answer.status, answer.params, answer.by) == (
            "beaten",
            None,
            0.3,
        )
        assert answer.maximum_exists is said
        text = repr(answer)
        assert "better parameter values than the fit's exist, by 0.3" in text
        assert "argued" in text and "they are not named" in text
        assert "Better parameters:" not in text
    # with them, nothing has to be argued
    named = repr(MaximumCheck.beaten([1, 2], 0.3))
    assert "not named" not in named and "argued" not in named
    # saved with a model, and of a model in parts
    model._proof = better
    again = sp.from_dict(json.loads(model.to_json()))
    assert again._proof == better
    # (parameters that were named are not kept, and that is what is said)
    model._proof = MaximumCheck.beaten([1, 2], 0.3)
    once = sp.from_dict(json.loads(model.to_json()))
    twice = sp.from_dict(json.loads(once.to_json()))
    for each in (once, twice):
        text = repr(each._proof)
        assert "Better parameters: not kept with the saved model" in text
        assert "not named" not in text and "argued" not in text
    parts = {"a": better, "b": MaximumCheck.beaten([1, 2], 0.5)}
    both = mc._checked_parts(parts)
    assert both.params == {"a": None, "b": [1, 2]} and both.by == 0.8
    assert mc._checked_parts({"a": better}).params is None


def test_a_saved_answer_of_another_kind_is_refused():
    saved = {**not_proven().to_dict(), "maximum_exists": "yes"}
    with pytest.raises(ValueError, match="'maximum_exists' must be"):
        sp.from_dict(saved)


def test_a_proven_peak_of_a_likelihood_with_no_highest_point(plugged):
    """An offset fit: no best answer, and the fit is at a peak all the
    same. The printed text says both."""
    region = "with the offset not within 0.01 of the first failure"
    plugged(None, MaximumCheck.peak(1e-4, "a slope that points in", region))
    x = [11.02, 11.37, 11.87, 13.42, 13.74, 14.09, 14.39, 15.0]
    model = sp.Weibull.fit(x, offset=True)
    assert model.maximum_exists is False
    answer = model.maximum_check()
    assert (answer.status, answer.maximum_exists) == ("peak", False)
    assert (answer.distance, answer.region) == (1e-4, region)
    text = repr(answer)
    assert "at a peak, within 0.0001 standard errors, argued: the" in text
    assert f"The highest      : {region}\n" in text
    assert "A best one exists: no, argued: the reasoning is not" in text
    assert "a slope that points in; the likelihood has no highest" in text


def _equations(plugged, said=None, slow=None):
    plugged(said, slow, measures=("estimating equations",))
    mc_entry = mc.PROOFS[0]._replace(model="BuckleyJamesModel")
    mc.PROOFS = (mc_entry, *mc.PROOFS[1:])
    return sp.BuckleyJames.fit(X, Z=[[0], [1], [0], [1], [1]])


def test_estimating_equations_have_a_root(plugged):
    model = _equations(plugged, True, MaximumCheck.root("solved", 0.0))
    answer = model.maximum_check()
    assert (answer.status, answer.maximum_exists) == ("root", True)
    assert "A root exists    : yes, argued: the reasoning is not" in repr(
        answer
    )
    ANSWERS["check"] = MaximumCheck.not_a_root("it jumps past 0")
    assert model.maximum_check().status == "not a root"
    ANSWERS["check"] = MaximumCheck.proven(1e-9)
    with pytest.raises(RuntimeError, match="no answer about"):
        model.maximum_check()


def test_a_likelihood_has_no_root(plugged):
    plugged(None, MaximumCheck.root("solved"))
    with pytest.raises(RuntimeError, match="no answer about"):
        not_proven().maximum_check()


def test_a_proof_made_with_a_fit_by_another_measure_is_kept():
    model = sp.Weibull.fit(X, how="MPS")
    model._proof = MaximumCheck.proven(1e-9, "concave")
    for each in (model, sp.from_dict(json.loads(model.to_json()))):
        # (proven when it was fitted, and not of the likelihood)
        assert each.maximum == "verified"
        assert each.maximum_exists is True
        answer = each.maximum_check()
        assert (answer.status, answer.gap) == ("proven", 1e-9)
        assert (answer.measure, answer.why) == ("MPS", "concave")


def fails(model):
    raise ZeroDivisionError("a bug in a proof")


def test_a_model_is_saved_and_printed_whatever_a_proof_does(monkeypatch):
    model = not_proven()
    entry = ProofEntry("Parametric", exists=f"{HERE}:fails")
    monkeypatch.setattr(mc, "PROOFS", (entry,))
    with pytest.raises(ZeroDivisionError):
        model.maximum_exists
    assert "maximum_exists" not in model.to_dict()
    assert repr(model) and model.to_json()
    assert sp.fit_best(X).params is not None


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_parts_at_a_peak(plugged):
    x, e = [1, 2, 3, 4, 6, 8], ["a", "b", "a", "b", "a", "b"]
    model = ParametricCompetingRisks.fit(x, e, dist=sp.Weibull)
    part = model.models["b"]
    part.maximum, part.maximum_gap = "not proven", None
    peak = MaximumCheck.peak(1e-4, region="inside")
    plugged((False, "it rises"), peak, spares=True)
    answer = model.maximum_check()
    assert (answer.status, answer.maximum_exists) == ("peak", False)
    assert (answer.distance, answer.region) == (1e-4, "of 'b', inside")


@pytest.mark.parametrize("distance", [-1.0, float("nan")])
def test_a_peak_needs_a_distance(distance):
    with pytest.raises(ValueError, match="distance must be"):
        MaximumCheck.peak(distance)


def test_a_proof_is_of_the_parameters_that_were_proven():
    model = sp.Weibull.fit(X)
    model.params = model.params.copy()
    assert model.maximum_check().status == "proven"
    changed = sp.Weibull.fit(X)
    changed.params = [1.0, 9.0]
    in_place = sp.Weibull.fit(X)
    in_place.params = np.array(in_place.params)
    in_place.params[0] = 1.0
    again = sp.from_dict(sp.Weibull.fit(X).to_dict())
    assert again.maximum_check().status == "proven"
    again.params = [1.0, 9.0]
    for model in (changed, in_place, again):
        answer = model.maximum_check()
        # (the data have a best answer still)
        assert (answer.status, answer.maximum_exists) == ("exists", True)
        assert "were changed" in answer.why


@pytest.mark.parametrize(
    "entry",
    [
        "x",
        {},
        {"status": "splendid"},
        {"status": ["proven"]},
        {"status": "proven", "maximum_exists": True},
        {"status": "proven", "maximum_exists": True, "gap": -1.0},
        {"status": "proven", "maximum_exists": "yes", "gap": 1e-9},
        {"status": "proven", "maximum_exists": 1, "gap": 1e-9},
        {"status": "peak", "maximum_exists": False},
        {"status": "peak", "distance": "near"},
        {"status": "beaten"},
        {"status": "beaten", "by": 0.3, "params": [1, 2]},
        {"status": "none", "maximum_exists": True},
        {"status": "root"},
        {"status": "proven", "maximum_exists": True, "gap": 0.0, "why": 3},
    ],
)
def test_a_saved_proof_that_is_none_is_refused(entry):
    saved = sp.Weibull.fit(X, how="MPS").to_dict()
    with pytest.raises(ValueError, match="'maximum_check'"):
        sp.from_dict({**saved, "maximum_check": entry})


def test_a_proof_and_a_quick_answer_are_both_saved():
    model = sp.Hypoexponential.fit(X, c=[0, 0, 1, 0, 1], stages=3)
    model._proof = MaximumCheck.peak(1e-4, region="inside")
    again = sp.from_dict(json.loads(model.to_json()))
    for each in (model, again):
        assert each.maximum_exists is True
        answer = each.maximum_check()
        assert (answer.status, answer.region) == ("peak", "inside")


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_parts_and_their_measures(plugged):
    x, e = [1, 2, 3, 4, 6, 8], ["a", "b", "a", "b", "a", "b"]
    fit = ParametricCompetingRisks.fit
    # (proven where every cause is)
    for dists, status in (
        ({"a": sp.Weibull, "b": sp.Weibull}, "proven"),
        ({"a": sp.Weibull, "b": sp.Gamma}, "exists"),
        ({"a": sp.Gamma, "b": sp.Gamma}, "exists"),
    ):
        spacings = fit(x, e, dist=dists, how="MPS")
        answer = spacings.maximum_check()
        assert (answer.status, answer.measure) == (status, "MPS")
    plugged(True, measures=("MPS",))
    assert spacings.maximum_exists is True
    mixed = fit(x, e, dist=sp.Weibull)
    mixed.models["b"] = spacings.models["b"]
    assert mixed.maximum_exists is None
    assert "different measures" in mixed.maximum_check().why


#: The registered fits with an option, and what it is
HELD = {
    "ConformanceGompertz": {"distribution"},
    "WeibullServiceAgeing[power]": {"fixed"},
}


@pytest.mark.parametrize(
    "case", [pytest.param(case, id=case.name) for case in CASES]
)
def test_no_two_answers_about_a_registered_fit_disagree(case):
    """Of the fit's own word, each proof plugged in, ``maximum_exists`` and
    ``maximum_check``. (The package asks them in turn, and stops at the
    first that knows, so a contradiction would pass in silence.)"""
    model = fitted(case)
    measure = mc.measure_of(model)
    if measure is None:
        return
    said = {}
    for entry in mc._entries(model, measure):
        if entry.exists is not None:
            answer = mc._function(entry.exists)(model)
            answer = answer[0] if isinstance(answer, tuple) else answer
            said[entry.exists] = answer
        if entry.check is not None:
            answer = mc._function(entry.check)(model)
            said[entry.check] = answer.maximum_exists
    said["maximum_exists"] = model.maximum_exists
    check = model.maximum_check()
    said["maximum_check"] = check.maximum_exists
    said["maximum"] = True if model.maximum == "verified" else None
    assert len({answer for answer in said.values()} - {None}) < 2, said
    if model.maximum == "verified":
        # (the parameters that the proof is about are the model's)
        assert check.status == "proven"
    # a proof of the model's own likelihood is not about a fit with an option
    options = mc.options_of(model)
    assert options == HELD.get(case.name, set()), "an option nobody gave"
    if not any(options <= set(e.allows) for e in mc._entries(model, measure)):
        by = (check.theorem, check.exists_theorem or "")
        assert not options or not any(by), (options, by)


def _limited_share():
    x, c = [*X, 20, 20, 20], [0] * 5 + [1] * 3
    return sp.Weibull.fit(x, c=c, lfp=True), "lfp_p", 0.99


def _zeros():
    return sp.Weibull.fit([0, 0, *X], zi=True), "f0", 0.9


def _intensity():
    model = sp.recurrent.ProportionalIntensityHPP.fit(
        [3, 8, 9, 4, 11], Z=[[0], [0], [0], [1], [1]], i=[1, 1, 1, 2, 2]
    )
    return model, "coeffs", np.array([9.0])


def _cox():
    model = sp.CoxPH.fit([1, 2, 3, 4], Z=[[0], [1], [0], [1]])
    return model, "beta", np.array([9.0])


@pytest.mark.parametrize("fit", [_limited_share, _zeros, _intensity, _cox])
def test_parameters_kept_beside_params_count_too(fit):
    model, name, value = fit()
    assert model.maximum_check().status == "proven"
    setattr(model, name, value)
    assert model.maximum_check().status == "exists"


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_changed_part_is_a_changed_whole():
    x, e = [1, 2, 3, 4, 6, 8], ["a", "b", "a", "b", "a", "b"]
    model = ParametricCompetingRisks.fit(x, e, dist=sp.Weibull)
    assert model.maximum_check().status == "proven"
    model.models["b"].params = np.array([1.0, 9.0])
    assert model.maximum_check().status == "exists"


def test_a_fit_in_another_unit_is_as_proven():
    model = sp.Weibull.fit(X)
    days = model.rescale_time(24)
    assert days.maximum_check().status == "proven"
    days.params = model.params
    assert days.maximum_check().status == "exists"


def test_saving_does_not_prove_changed_parameters():
    model = sp.Weibull.fit(X)
    model.params = np.array([1.0, 9.0])
    saved = sp.from_dict(json.loads(model.to_json()))
    for each in (saved, model.rescale_time(24)):
        assert each.maximum == "not proven"
        assert each.maximum_exists is True
        assert each.maximum_check().status == "exists"


def test_a_proof_after_the_data_said_nothing(plugged):
    """The fit is proven to be the best, which the data did not tell; and
    where the proof itself leaves open that there is one, no more is said."""
    plugged(
        (None, "no rule for windows"), MaximumCheck.proven(1e-9, "a cover")
    )
    answer = not_proven().maximum_check()
    assert answer.maximum_exists is True
    assert "a cover; the data alone did not tell beforehand" in answer.why
    assert "no rule for windows" in answer.why
    assert "the fit is the best, within 1e-09, argued: the" in repr(answer)
    plugged(None, MaximumCheck.proven(1e-9, "a cover", exists=None))
    text = repr(not_proven().maximum_check())
    assert "the fit is the best" not in text
    assert "no other values are better by more than the gap, within" in text
    assert "A best one exists: not known" in text


PAGE = "Proofs That a Fit Has a Solution: "


@pytest.mark.parametrize(
    "fit, theorem",
    [
        # one look at the slopes, where the solved fit ended
        (lambda: sp.Logistic.fit(X), "proofs/logistic_solved: Theorem 4"),
        (
            lambda: sp.LogLogistic.fit(X, c=[0, 0, 1, 0, 1]),
            "proofs/logistic_solved: Theorem 4",
        ),
        (lambda: sp.DiscreteWeibull.fit(X), PAGE + "Theorems 5 and 6"),
        (
            lambda: sp.DiscreteWeibull.fit(X, c=[0, 0, 1, 0, 1]),
            PAGE + "Theorems 5 and 6",
        ),
        # a formula, on complete data
        (lambda: sp.Normal.fit(X), PAGE + "Theorem 1"),
        # start-stop rows of one unit, which cancel
        (
            lambda: sp.Weibull.fit([5, 7, 9], c=[1, 0, 0], tl=[0, 5, 0]),
            "proofs/weibull_one_way: Theorem 4",
        ),
        # the one equation for the shape
        (lambda: sp.Weibull.fit(X), "proofs/weibull_one_way: Theorem 4"),
        (
            lambda: sp.Weibull.fit(X, tl=1),
            "proofs/weibull_direct_late: Theorems 1 and 2",
        ),
        (
            lambda: sp.Weibull.fit([0, *X], zi=True),
            "proofs/weibull_one_way: Theorem 4; proofs/weibull_direct_late: ",
        ),
        # a ceiling over every other law
        (
            lambda: sp.Weibull.fit(X, tl=1, tr=30),
            "proofs/counting_peaks: Theorems 10a, 10b and 11",
        ),
        # what the pages do not cover
        (lambda: sp.Exponential.fit(X, tl=1), ""),
        (lambda: sp.Weibull.fit(X, fixed={"beta": 2.0}), ""),
        (lambda: sp.Exponential.fit(X), ""),
        (lambda: sp.CoxPH.fit([1, 2, 3, 4], Z=[[0], [1], [0], [1]]), ""),
    ],
)
def test_a_proven_fit_names_its_theorem(fit, theorem):
    model = fit()
    assert model.maximum == "verified"
    answer = model.maximum_check()
    assert answer.theorem.startswith(theorem)
    assert bool(answer.theorem) == bool(theorem)
    text = repr(answer)
    if theorem:
        # (the ceiling is for the best one; that there is one is by the rows)
        by_the_rows = theorem.startswith(PAGE) or theorem.endswith(
            ("one_way: Theorem 4", "logistic_solved: Theorem 4")
        )
        by = PAGE if by_the_rows else "proofs/truncated: "
        # (with zeros split off, that there is one is not written out)
        zeros = "; " in theorem
        there_is = "argued:" if zeros else rf"(proven|worked out) \({by}The"
        known = r", (proven \(|worked out \(not )checked by Lean\)\n"
        assert re.search(f"{known}A best one exists: yes, {there_is}", text)
        assert answer.known_by in ("proven", "worked out")
        assert f"Theorem          : {answer.theorem}\n" in text
        assert ("argued" in text) is zeros
    else:
        said = "argued: the reasoning is not written out yet\n"
        assert text.count(said) == 2 and "proven" not in text
        assert answer.known_by == "argued"


#: Fits, and how it is known that they are the best, and that there is one
KNOWN_BY = [
    (lambda: sp.Weibull.fit(X), "proven", "proven"),
    (lambda: sp.Weibull.fit(X, tl=1, tr=30), "proven", "worked out"),
    # (with late entry Lean has how far off the shape is, and no likelihood)
    (lambda: sp.Weibull.fit(X, tl=1), "worked out", "proven"),
    (lambda: sp.LogLogistic.fit(X), "proven", "proven"),
    # (solved, by a rule that Lean has not)
    (lambda: sp.Gumbel.fit(X), "worked out", "proven"),
    (lambda: sp.Normal.fit(X, c=[0, 0, 1, 0, 1]), "worked out", "proven"),
    # (searched for, as the weights differ)
    (lambda: sp.Normal.fit(X, w=[1, 2, 1, 1, 1]), "proven", "proven"),
    (lambda: sp.Gumbel.fit(X, w=[1, 2, 1, 1, 1]), "proven", "proven"),
    (lambda: sp.Gamma.fit(X), "worked out", "worked out"),
    (lambda: sp.DiscreteWeibull.fit(X), "proven", "proven"),
    (lambda: sp.Exponential.fit(X), "argued", "argued"),
    (lambda: sp.KaplanMeier.fit(X), "proven", "proven"),
    (lambda: sp.Weibull.fit(X, how="MPP"), "proven", "proven"),
    (
        lambda: sp.AFT(sp.LogLogistic).fit(X, Z=[0, 1, 0, 1, 1]),
        *("proven", "worked out"),
    ),
    (
        lambda: sp.LogisticPO.fit(X, Z=[0, 1, 0, 1, 1]),
        *("proven", "worked out"),
    ),
    (
        lambda: sp.WeibullPH.fit(X, Z=[0, 1, 0, 1, 1]),
        *("proven", "worked out"),
    ),
]


@pytest.mark.parametrize("fit, best, there_is", KNOWN_BY)
def test_only_what_lean_has_checked_is_called_proven(fit, best, there_is):
    answer = fit().maximum_check()
    assert (answer.status, answer.known_by) == ("proven", best)
    text = repr(answer)
    assert f"A best one exists: yes, {there_is}" in text
    lean = {"proven": "(checked by", "worked out": "(not checked by"}
    assert best == "argued" or f", {best} {lean[best]} Lean)" in text


def test_a_model_that_only_has_a_law_is_not_of_it():
    t, y = [1, 1, 2, 2, 4, 4], [9.0, 8.5, 8.1, 7.7, 6.0, 5.5]
    model = sp.DestructiveDegradation.fit(t, y, threshold=2)
    assert mc.law_of(model) == ""
    assert "proven" not in repr(model.maximum_check())


def test_a_saved_check_does_not_say_what_lean_has():
    """It is looked up again, so that a new proof is said of an old model."""
    model = sp.Weibull.fit(X, how="MPS")
    saved = json.loads(model.to_json())["maximum_check"]
    assert not {"_by_lean", "known_by"} & set(saved)
    assert sp.from_dict(model.to_dict()).maximum_check().known_by


def test_what_has_no_grounds_says_none():
    assert MaximumCheck.not_known("no data").known_by == ""
    assert MaximumCheck.beaten([1.0], 0.1, "a search").known_by == ""
    assert MaximumCheck.beaten(None, 0.1, "a limit").known_by == "argued"


ADDITIVE = "proofs/additive_distributional: Theorem"


@pytest.mark.parametrize("dist", ["Exponential", "Rayleigh"])
@pytest.mark.parametrize(
    "rows, there_is",
    [
        ({}, " A13"),
        ({"tl": 1.0}, " A13"),
        ({"c": [0, 1, 0, 0, 1, 0]}, " A13"),
        # one found failed at its first look, or a coefficient held: the
        # words of A13 do not cover it
        ({"c": [0, -1, 0, 0, 1, 0]}, ""),
        ({"fixed": {"coef_0": 0.01}}, ""),
    ],
)
def test_an_additive_hazard_names_its_theorems(dist, rows, there_is):
    x, Z = [3, 5, 8, 9, 12, 15], [0, 1, 0, 1, 0, 1]
    model = sp.AH(getattr(sp, dist)).fit(x, Z=Z, **rows)
    answer = model.maximum_check()
    assert model.maximum == "verified" and model.maximum_exists is True
    assert answer.theorem == ADDITIVE + " A14"
    assert answer.exists_theorem == (ADDITIVE + there_is if there_is else "")


@pytest.mark.parametrize("dist", ["Exponential", "Rayleigh"])
@pytest.mark.parametrize(
    "Z",
    [
        # no weights cancel covariates that are all above 0, however small
        np.array([1, 2, 1.5, 1, 3, 2]),
        np.array([1, 2, 1.5, 1, 3, 2]) * 1e-9,
        np.array([1, 2, 1.5, 1, 3, 1e12]),
    ],
)
def test_covariates_that_cannot_cancel_name_no_theorem(dist, Z):
    model = sp.AH(getattr(sp, dist)).fit([3, 5, 8, 9, 12, 15], Z=Z)
    assert model.maximum_check().exists_theorem in ("", None)


def test_an_additive_hazard_in_a_window_names_its_theorem():
    x, Z = [3, 5, 8, 9, 12, 15], [0, 1, 0, 1, 0, 1]
    answer = sp.ExponentialAH.fit(x, Z=Z, tr=20).maximum_check()
    assert answer.theorem.startswith(ADDITIVE + " A15; ")
    assert answer.exists_theorem == ADDITIVE + " A16"
    # (early on the whole by its weights alone)
    late = dict(x=[2, 8, 8, 3, 4], Z=[0, 0, 0, 1, 1], tr=10)
    answer = sp.ExponentialAH.fit(**late, w=[9, 1, 1, 1, 1]).maximum_check()
    assert answer.exists_theorem == ADDITIVE + " A16"
    # (covariates that name no groups)
    answer = sp.ExponentialAH.fit(x, Z=[0, 1, 2, 3, 1, 2], tr=30)
    assert answer.maximum_check().exists_theorem == ""


SHARE = "proofs/limited_share: Theorem"
GAMMA = "proofs/gamma_beta_gompertz: Theorem 18"


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    "dist, x, c, fit, there_is",
    [
        # failures and running units: Theorem 6; the condition by family
        ("Normal", [4, 7, 9, 12, 20, 20], [0] * 4 + [1] * 2, " 6", " 1"),
        ("Rayleigh", [4, 7, 9, 12, 20, 20], [0] * 4 + [1] * 2, " 6", " 3"),
        ("Gamma", [4, 7, 9, 12, 20, 20], [0] * 4 + [1] * 2, " 6", GAMMA),
        ("Gompertz", [4, 7, 9, 12, 20], [0, 0, 0, -1, 1], "", GAMMA),
        # shown by triangles, whose last step is not written out
        ("Weibull", [4, 7, 9, 12, 20, 20], [0] * 4 + [1] * 2, "", " 1"),
        ("Normal", [4, 7, 9, 12, 20], [0, 0, 0, -1, 1], "", " 1"),
        ("Weibull", [[1, 3], [4, 6], [20, 20]], [2, 2, 1], "", " 2"),
        ("Exponential", [5, 10], [1, -1], "", " 4"),
    ],
)
def test_a_limited_share_names_its_theorems(dist, x, c, fit, there_is):
    model = getattr(sp, dist).fit(x, c=c, lfp=True)
    answer = model.maximum_check()
    there_is = there_is if there_is == GAMMA else SHARE + there_is
    assert answer.theorem == (SHARE + fit if fit else "") or (
        answer.status == "exists"  # (whose theorem is of there being one)
        and answer.theorem == there_is
    )
    by = answer.exists_theorem
    by = answer.theorem if by is None else by
    assert by == there_is


def test_a_saved_model_does_not_deny_its_theorem():
    text = repr(sp.from_dict(sp.Weibull.fit(X).to_dict()).maximum_check())
    assert "saved without its data" in text and "not written out" not in text
    assert text.count("as was found when it was fitted") == 2
    assert "proven" not in text


def test_a_best_one_has_a_theorem_of_its_own(plugged, monkeypatch):
    """That the fit is at a peak does not say that there is a highest one,
    nor the other way round; and saving keeps the two apart."""
    by_lean = {"fit": {}, "exists": {"b: Theorem 2": ()}, "count": {}}
    monkeypatch.setattr(theorems, "_BY_LEAN", by_lean)
    monkeypatch.setitem(by_lean, "fit", {"a: Theorem 1": ()})
    peak = dataclasses.replace(MaximumCheck.peak(1e-4), theorem="a: Theorem 1")
    plugged((True, "closed"), peak)
    text = repr(not_proven().maximum_check())
    # (of a peak Lean has nothing)
    said = "standard errors, worked out (not checked by Lean)\n"
    assert f"{said}A best one exists: yes, argued" in text
    plugged((True, "closed", "b: Theorem 2"), peak)
    text = repr(not_proven().maximum_check())
    assert "yes, proven (b: Theorem 2, checked by Lean)" in text
    plugged((True, "closed", "b: Theorem 2"), None)
    answer = not_proven().maximum_check()
    assert (answer.status, answer.theorem) == ("exists", "b: Theorem 2")
    assert "a best answer, worked out (not checked by Lean); whether" in repr(
        answer
    )
    for by, said in (
        ("", "argued"),
        (None, "worked out (not checked by Lean)"),
        ("b: Theorem 2", "proven (b: Theorem 2, checked by Lean)"),
    ):
        model = sp.Weibull.fit(X, how="MPS")
        model._proof = dataclasses.replace(
            MaximumCheck.proven(1e-9),
            theorem="a: Theorem 1",
            exists_theorem=by,
        )
        for each in (model, sp.from_dict(json.loads(model.to_json()))):
            text = repr(each.maximum_check())
            assert f"A best one exists: yes, {said}" in text


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_model_in_parts_names_the_theorems_of_all_or_none():
    x, e = [1, 2, 3, 4, 6, 8], ["a", "b", "a", "b", "a", "b"]
    model = ParametricCompetingRisks.fit(x, e, dist=sp.Weibull)
    answer = model.maximum_check()
    assert answer.theorem == "proofs/weibull_one_way: Theorem 4"
    assert answer.exists_theorem == PAGE + "Theorems 2 and 3"
    model.models["b"] = sp.Exponential.fit(x)
    answer = model.maximum_check()
    assert (answer.theorem, answer.exists_theorem) == ("", "")
    assert "proven" not in repr(answer)


def test_a_slow_proof_names_its_theorem_and_keeps_it(plugged):
    answer = dataclasses.replace(
        MaximumCheck.proven(1e-9), theorem="proofs/gamma: Theorem 3"
    )
    plugged(None, answer)
    model = not_proven()
    assert "proofs/gamma: Theorem 3" in repr(model.maximum_check())
    model = sp.Weibull.fit(X, how="MPS")
    model._proof = answer
    again = sp.from_dict(json.loads(model.to_json()))
    assert again.maximum_check().theorem == "proofs/gamma: Theorem 3"


def test_a_theorem_that_lean_has_not_checked_proves_nothing(plugged):
    peak = dataclasses.replace(MaximumCheck.peak(1e-4), theorem="a: Theorem 1")
    plugged((True, "closed", "b: Theorem 2"), peak)
    text = repr(not_proven().maximum_check())
    assert "proven" not in text
    assert text.count("not checked by Lean)") == 2


Z = [[0], [1], [0], [1], [1], [0]]


def _own_link():
    link = sp.ProportionalHazardsFitter(
        "Linear",
        sp.Weibull,
        lambda Z, *params: 1.0 + anp.dot(Z, anp.array(params)),
        "Linear [1 + beta'Z]",
        phi_bounds=lambda Z: ((0, None),) * Z.shape[1],
        phi_param_map=lambda Z: {f"b{i}": i for i in range(Z.shape[1])},
        phi_init=lambda Z: np.full(Z.shape[1], 0.5),
    )
    return link.fit([9, 4, 12, 7, 5, 15], Z=Z)


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    "fit, option",
    [
        (lambda x: sp.WeibullPH.fit(x, Z=Z, penalizer=0.1), "penalty"),
        (lambda x: sp.CoxPH.fit(x, Z=Z, penalizer=0.1), "penalty"),
        (lambda x: sp.WeibullPH.fit(x, Z=Z, fixed={"beta": 2.0}), "fixed"),
        (lambda x: sp.Gamma.fit(x, fixed={"alpha": 2.0}), "fixed"),
        (lambda x: _own_link(), "link"),
    ],
)
def test_a_proof_is_not_asked_of_another_likelihood(
    plugged, monkeypatch, fit, option
):
    """A theorem speaks of one likelihood: a line of the table that does not
    allow an option gives such a fit neither an answer nor a theorem."""
    model = fit([9, 4, 12, 7, 5, 15])
    assert option in mc.options_of(model)
    measure = mc.measure_of(model)
    entry = ProofEntry(
        type(model).__name__,
        exists=f"{HERE}:exists",
        check=f"{HERE}:check",
        measures=(measure,),
        theorem=f"{HERE}:names_one",
    )
    plugged((True, "closed", "a: Theorem 1"), MaximumCheck.none("it rises"))
    monkeypatch.setattr(mc, "PROOFS", (entry,))
    assert mc.asked(model).exists is None
    answer = model.maximum_check()
    assert answer.theorem == "" and not answer.exists_theorem
    allowed = entry._replace(allows=tuple(mc.options_of(model)))
    monkeypatch.setattr(mc, "PROOFS", (allowed,))
    assert mc.asked(model).exists is True


def names_one(model):
    return "a: Theorem 1"


class Halved(Weibull_):
    """A law of the user's own that is still called a Weibull: a mixture
    that never gathers at one time."""

    def sf(self, x, *params):
        return 0.5 * (super().sf(x, *params) + anp.exp(-anp.array(x) / 9.0))

    def ff(self, x, *params):
        return 1.0 - self.sf(x, *params)

    def df(self, x, *params):
        other = anp.exp(-anp.array(x) / 9.0) / 9.0
        return 0.5 * (super().df(x, *params) + other)

    def hf(self, x, *params):
        return self.df(x, *params) / self.sf(x, *params)

    def Hf(self, x, *params):
        return -anp.log(self.sf(x, *params))

    def log_sf(self, x, *params):
        return anp.log(self.sf(x, *params))

    def log_ff(self, x, *params):
        return anp.log(self.ff(x, *params))

    def log_df(self, x, *params):
        return anp.log(self.df(x, *params))


Halved.__name__ = "Weibull_"  # (as the package's own class is)


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("options", [{}, {"tl": 1.0}, {"lfp": True}])
def test_a_law_of_the_users_own_gets_no_theorem(options):
    x, c = [*X, 20, 20], [0, 0, 0, 0, 0, 1, 1]
    model = Halved("Weibull").fit(x, c=c, **options)
    assert mc.options_of(model) == {"distribution"}
    assert model.maximum != "verified"
    answer = model.maximum_check()
    assert (answer.status, model.maximum_exists) == ("not known", None)
    assert "a distribution of the user's own" in answer.why


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("options", [{}, {"tl": 1.0}, {"lfp": True}])
def test_a_law_of_the_users_own_is_not_refused_by_its_name(options):
    """One failure time explains these rows, which is a Weibull's reason."""
    data = dict(x=[5, 8, 9, 20], c=[0, -1, -1, -1], **options)
    with pytest.raises(NoFiniteMaximumError, match="single failure time"):
        sp.Weibull.fit(**data)
    model = Halved("Weibull").fit(**data)
    assert model.maximum != "verified" and model.maximum_exists is None


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_label_alone_does_not_say_that_there_is_none():
    x, Z = [4, 5, 6, 9], [[1], [1], [1], [0]]
    model = sp.WeibullAH.fit(x, Z=Z, center=True)
    assert model.maximum == "local maximum"
    assert model.maximum_exists is None
    # (without the centring a theorem covers it, tried in fractions)
    answer = sp.WeibullAH.fit(x, Z=Z).maximum_check()
    assert answer.maximum_exists is False
    assert "additive_distributional: Theorem A11" in repr(answer)
    # an offset's comes from comparing the ages
    x = [11.02, 11.37, 11.87, 13.42, 13.74, 14.09, 14.39, 15.0]
    assert sp.Weibull.fit(x, offset=True).maximum_exists is False


FIRST = "Proofs That a Fit Has a Solution"


@pytest.mark.parametrize(
    "text",
    [
        f"{FIRST}: Theorem 1; proofs/x: Lemma C",
        f"{FIRST}: Theorems 1 to 9",
        f"{FIRST}: Theorem 5, proofs/unwritten",
        f"{FIRST}: Theorem 5 and more",
        f"{FIRST}: Theorems 5 and 60",
        f"see {FIRST}: Theorem 5",
        f"{FIRST}: Theorem 5; ",
        f"{FIRST}: Theorem 5; and more",
        "",
    ],
)
def test_a_text_taken_up_in_part_is_not_read(text):
    assert not theorems.is_read(text)


def test_what_is_read_is_named_whole():
    for text in (f"{FIRST}: Theorem 5", f"{FIRST}: Theorems 1, 2 and 3"):
        assert theorems.is_read(text)
        for name in ("a", ("healthy", "ill (1)"), "a; b, c", "it's", 3):
            assert theorems.is_read(f"of {name!r}, {text}; of 'b', {text}")
    for name in theorems.READ:
        assert theorems.theorems_in(name) == {name}


Y, S = [9, 7, 8, 5, 6, 3], [1, 1, 2, 2, 3, 3]


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    "fit, options",
    [
        # the model holds its life parameter itself
        (lambda al: al.fit(Y, Z=S), set()),
        (lambda al: al.fit(Y, Z=S, fixed={"beta": 2.0}), {"fixed"}),
        # no penalty
        (lambda _: sp.CoxPH.fit(X + [20], Z=Z, penalizer=0), set()),
        (lambda _: sp.WeibullPH.fit(X + [20], Z=Z, penalizer=0), set()),
        (lambda _: sp.AalenAdditive.fit(X + [20], Z=Z), set()),
        (
            lambda _: sp.AalenAdditive.fit(X + [20], Z=Z, penalizer=0.1),
            {"penalty"},
        ),
    ],
)
def test_an_option_is_one_that_the_user_gave(fit, options):
    model = fit(sp.AcceleratedLife(sp.Weibull, sp.life_models.Power))
    assert mc.options_of(model) == options


AROUND_0 = [[-1], [1], [-1], [1], [1], [-1]]


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    "fit",
    [
        lambda law: sp.GeneralizedRenewal.fit([1, 3, 4, 8, 9], dist=law),
        lambda law: sp.GeneralizedOneRenewal.fit([1, 3, 4, 8, 9], dist=law),
        lambda law: sp.ProportionalIntensityRenewal.fit(
            [1, 3, 4, 8, 9, 2, 3, 7, 8, 10],
            Z=[[-1]] * 5 + [[1]] * 5,
            i=[1] * 5 + [2] * 5,
            dist=law,
        ),
        lambda law: sp.PH(law).fit([9, 4, 12, 7, 5, 15], Z=AROUND_0),
        lambda law: sp.AFT(law).fit([9, 4, 12, 7, 5, 15], Z=AROUND_0),
        lambda law: sp.PO(law).fit([9, 4, 12, 7, 5, 15], Z=AROUND_0),
        lambda law: sp.DegradationAnalysis.fit(
            np.tile([1.0, 2.0, 3.0], 5),
            np.outer([0.5, 0.7, 0.9, 1.2, 1.4], [1, 2, 3]).ravel(),
            np.repeat(np.arange(5), 3),
            threshold=10,
            distribution=law,
        ),
        lambda law: sp.MixtureModel.fit([*X, 30, 33, 40], dist=law, m=2),
    ],
)
def test_the_law_of_a_model_is_found_wherever_it_is_kept(fit):
    assert mc.options_of(fit(Halved("Weibull"))) == {"distribution"}
    assert mc.options_of(fit(sp.Weibull)) == set()


def test_the_list_of_those_read_is_spelled_out():
    assert f"{FIRST}: Lemma 2" in theorems.READ
    for name in ("A11", "E2", "L4"):
        page = "proofs/additive_distributional"
        assert f"{page}: Theorem {name}" in theorems.READ
    assert "proofs/additive_distributional: Theorem E1" not in theorems.READ
    assert "proofs/semiparametric: Lemma C" in theorems.READ
    assert "proofs/multistate: Theorem 27" not in theorems.READ
    assert theorems.QUOTING <= theorems.READ


def test_a_proof_by_a_quoted_theorem_says_so(plugged):
    plugged((True, "closed", "proofs/copulas: Theorem 3"), None)
    text = repr(not_proven().maximum_check())
    assert "worked out (not checked by Lean), given a quoted theorem" in text


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_the_word_of_a_fit_that_went_by_a_name_is_taken_back():
    """A fit that calls itself verified for a law of the user's own."""
    model = Halved("Weibull").fit(X)
    model.maximum, model.maximum_gap = "verified", 1e-9
    assert (model.maximum, model.maximum_gap) == ("not proven", None)
    assert model.maximum_exists is None
    # or that got past that
    model.__dict__.update(maximum="verified", maximum_gap=1e-9)
    assert model.maximum_exists is None
    assert model.maximum_check().status == "not known"
    ours = sp.Weibull.fit(X)
    assert ours.maximum == "verified" and ours.maximum_gap is not None


def _bounded_ph(bounds):
    ours = sp.PH(sp.Weibull)
    return sp.ProportionalHazardsFitter(
        "Bounded",
        sp.Weibull,
        LogLinearPhi.phi,
        ours.phi_name,
        phi_bounds=bounds,
        phi_param_map=lambda Z: {f"b{i}": i for i in range(Z.shape[1])},
        phi_init=lambda Z: np.full(Z.shape[1], 0.5),
    )


class OwnPower(Power_):
    """A life model of the user's own."""


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    "fitter, options",
    [
        (lambda: _bounded_ph(lambda Z: ((0, None),) * Z.shape[1]), "bounds"),
        (lambda: _bounded_ph(((0, 5),)), "bounds"),
        (lambda: _bounded_ph(lambda Z: ((None, None),) * Z.shape[1]), ""),
        (lambda: sp.PH(sp.Weibull), ""),
        (lambda: sp.AFT(sp.Weibull), ""),
        (lambda: sp.PO(sp.Weibull), ""),
        (lambda: sp.AH(sp.Weibull), ""),
    ],
)
def test_bounds_on_the_coefficients_are_an_option(fitter, options):
    """The one regression that takes any is a proportional hazards fitter
    of the user's own making."""
    model = fitter().fit([9, 4, 12, 7, 5, 15], Z=AROUND_0)
    assert mc.options_of(model) == ({options} if options else set())


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_life_model_of_the_users_own_is_a_link_of_theirs():
    ours = sp.life_models.Power
    own = OwnPower.__new__(OwnPower)
    own.__dict__.update(ours.__dict__)
    for life, options in ((own, {"link"}), (ours, set())):
        model = sp.AcceleratedLife(sp.Weibull, life).fit(Y, Z=S)
        assert mc.options_of(model) == options


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_bounds_silence_a_claim_from_the_data(monkeypatch):
    entry = ProofEntry("ParametricRegressionModel", exists=f"{HERE}:exists")
    monkeypatch.setattr(mc, "PROOFS", (entry,))
    monkeypatch.setitem(ANSWERS, "exists", (True, "closed", "a: Theorem 1"))
    monkeypatch.setitem(ANSWERS, "spares", False)
    for bounds, exists in ((((0, 5),), None), (((None, None),), True)):
        model = _bounded_ph(bounds).fit([9, 4, 12, 7, 5, 15], Z=AROUND_0)
        assert mc.asked(model).exists is exists


def _users(base):
    """A law, or a process of events, of the user's own that kept the name
    of SurPyval's class, and what it inherits."""
    if isinstance(base, type):
        return type(base.__name__, (base,), {"__module__": "users"})
    kind = type(base)
    own = type(kind.__name__, (kind,), {"__module__": "users"})
    law = own.__new__(own)
    law.__dict__.update(base.__dict__)
    return law


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    "name",
    ["LogNormal", "Normal", "InverseGaussian", "Exponential", "Weibull"],
)
def test_a_law_that_inherits_an_answer_is_not_proven_by_it(name):
    for law, ours in ((_users(getattr(sp, name)), False), (None, True)):
        model = (law or getattr(sp, name)).fit(X)
        assert (model.maximum == "verified") == ours
        assert (model.maximum_gap is not None) == ours
        assert model.maximum_exists is (True if ours else None)
        assert ("proven" in repr(model.maximum_check())) <= ours


@pytest.mark.parametrize("what", ["law", "parameters"])
def test_a_fit_changed_by_hand_is_not_saved_as_verified(what):
    """What was proven is not about the law, or the parameters, that the
    dictionary has."""
    model = sp.Weibull.fit(X)
    before = model.to_dict()
    assert before["maximum"] == "verified" and "maximum_gap" in before
    if what == "law":
        model.dist = _users(sp.Weibull)
    else:
        model.params = [1.0, 9.0]
    saved = model.to_dict()
    assert saved["maximum"] == "not proven" and "maximum_gap" not in saved
    assert model.maximum_check().status != "proven"
    # (that there is a best answer is about the data and the law alone)
    assert saved.get("maximum_exists") is model.maximum_exists
    assert model.maximum_exists is (None if what == "law" else True)


# Ten units with a covariate, and one beside it that the data cannot tell
T = [4, 7, 9, 12, 15, 20, 3, 8, 11, 6]
T_C = [0, 0, 1, 0, 0, 1, 0, 0, 0, 1]
T_E = ["a", "b", None, "a", "b", None, "a", "b", "a", None]
ONE = np.array([0, 1, 0, 1, 0, 1, 1, 0, 1, 0.0])
BESIDE = {"twice": ONE, "constant": np.ones(10), "zero": np.zeros(10)}
# Four items, two events each and then watched to 10
R_X = [1, 4, 10, 2, 5, 10, 3, 4, 10, 2, 7, 10]
R_C = [0, 0, 1] * 4
R_I = np.repeat([1, 2, 3, 4], 3)
R_ONE = np.repeat([0.0, 1.0, 1.0, 0.0], 3)
R_BESIDE = {"twice": R_ONE, "constant": np.ones(12), "zero": np.zeros(12)}
# One fit of each kind of fitter: some models keep theirs, and some do not
USERS_FITS = {
    "WeibullPH": lambda f: f.fit(T, Z=ONE[:, None], c=T_C),
    "LogNormalAFT": lambda f: f.fit(T, Z=ONE[:, None], c=T_C),
    "CoxPH": lambda f: f.fit(T, Z=ONE[:, None], c=T_C),
    "RoystonParmarPH": lambda f: f.fit(T, Z=ONE[:, None], c=T_C),
    "RoystonParmar": lambda f: f.fit(T, c=T_C),
    "HPP": lambda f: f.fit(R_X, i=R_I, c=R_C),
    "ProportionalIntensityHPP": lambda f: f.fit(
        R_X, Z=R_ONE[:, None], i=R_I, c=R_C
    ),
    "AndersenGill": lambda f: f.fit(R_X, Z=R_ONE[:, None], i=R_I, c=R_C),
    # fitters with a class method, and models that are their own fitters
    "WienerProcess": lambda f: f.fit(
        np.tile([0.0, 1, 2, 3], 2),
        [0, 1.1, 1.9, 3.2, 0, 0.8, 2.1, 2.9],
        i=np.repeat([1, 2], 4),
        threshold=9,
    ),
    "DiscreteTimeRegression": lambda f: f.fit(
        [1, 2, 3, 1, 2, 3, 1, 2, 3, 2], Z=ONE[:, None], c=T_C
    ),
    "BivariateTurnbull": lambda f: f.fit([[1, 2, 3, 4, 2], [2, 1, 4, 3, 5]]),
    "ParametricCompetingRisks": lambda f: f.fit(
        [1, 2, 3, 4, 6, 8, 9, 11], list("abababab"), dist=sp.Weibull
    ),
}


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("name", USERS_FITS)
def test_a_class_of_the_users_own_gets_none_of_our_proofs(name):
    """Any formula can be another in it, on our distributions too."""
    where = (sp, sp.recurrent, sp.multivariate)
    ours = next(getattr(m, name) for m in where if hasattr(m, name))
    theirs = _users(ours)
    fit = USERS_FITS[name]
    assert fit(ours).maximum == "verified"
    model = fit(theirs)
    for each in (model, copy.deepcopy(model)):
        assert each.maximum != "verified" and each.maximum_gap is None
        assert each.maximum_exists is None
        assert each.maximum_check().status == "not known"
    # and ours are as they were
    assert fit(ours).maximum == "verified"


#: Fitters whose class says nothing of a user's own derived from it: their
#: models make no claim by a proof, or keep the fitter or the copula, which
#: tells. One that gets a proof has to go under ``ToldApart``.
NOT_TOLD_APART = {
    *("BinomialRegression_", "EquivalenceFitter", "ServiceAgeingFitter"),
    *("CrowAMSAADiscrete_", "GompertzGrowth_", "ModifiedGompertzGrowth_"),
    *("LloydLipow_", "WeibullEffort", "CopulaRegression", "VineFitter"),
    "Dabrowska",
}


def test_every_fitter_tells_a_class_of_the_users_own_apart():
    """A fitter under ``ToldApart``, or a model that is its own fitter."""
    found = set()
    for module in (sp, sp.recurrent, sp.multivariate):
        for name in {*dir(module), *getattr(module, "_LAZY", ())}:
            fitter = getattr(module, name)
            kind = fitter if isinstance(fitter, type) else type(fitter)
            if hasattr(fitter, "fit") and not name.startswith("_"):
                if kind.__module__.startswith("surpyval."):
                    found.add(kind)
    assert len(found) > 80
    left = {
        kind.__name__
        for kind in found
        if not issubclass(kind, (ToldApart, SerialisableMixin))
    }
    assert left == NOT_TOLD_APART


#: A chance of failure that hardly rises with age: the best Gompertz is
#: above a constant one by less than a double can tell
LEVEL = {"x": [27, 28, 29], "c": [1, -1, 1], "n": [7, 32, 28]}
#: The default start ends in the Geometric limit, 2e-4 below the best
SHORT = {
    "x": [2, 9, 15, 16, 20, 27],
    "c": [1, 0, 0, 1, 0, 1],
    "n": [1, 23, 1, 7, 7, 34],
}


def test_no_fit_denies_a_best_answer_that_is_shown_to_exist():
    with pytest.warns(UserWarning, match="There is a best answer") as said:
        model = sp.Gompertz.fit(**LEVEL)
    assert len(said) == 1 and "No finite maximum" not in str(said[0].message)
    assert "no other start that was tried" in str(said[0].message)
    assert model.maximum == "unverified" and model.maximum_exists is True
    assert "no other start that it tried" in model.maximum_check().why
    # its curvature is no better than that of one with no finite maximum
    again = sp.from_dict(json.loads(json.dumps(model.to_dict())))
    for each in (model, copy.deepcopy(model), again):
        assert each.maximum == "unverified" and each.maximum_exists is True
        with pytest.warns(UserWarning, match="did not reach the maximum"):
            assert np.isnan(each.param_cb("rate")).all()
    saved = {**model.to_dict(), "stopped_short": "by a mile"}
    with pytest.raises(ValueError, match="'stopped_short' must be one of"):
        sp.from_dict(saved)
    # (a refit whose caller reads its label ends as it did)
    with quiet_maximum_warnings():
        assert sp.Gompertz.fit(**LEVEL).maximum == "no finite maximum"


def test_a_best_answer_that_exists_is_looked_for_from_other_starts():
    with quiet_maximum_warnings():
        stopped = sp.BetaGeometric.fit(**SHORT)
    assert stopped.maximum == "no finite maximum"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.BetaGeometric.fit(**SHORT)
    assert model.maximum == "verified" and model.maximum_exists is True
    assert model.neg_ll() < stopped.neg_ll() - 1e-4


def test_the_best_is_looked_for_by_the_data_too():
    """The search ends at a shape of -18625, 0.30 below the best, and no
    start about that is of use. (The ceiling over the shape proves the one
    found.)"""
    ages, n = [27, 23, 2, 1, 6, 16], [33, 28, 34, 21, 25, 1]
    model = sp.Gompertz.fit(ages, c=[1, 1, -1, 1, 1, -1], n=n)
    assert model.maximum == "verified"
    assert model.neg_ll() == pytest.approx(78.9931, abs=1e-4)
    assert model.params == pytest.approx([-2.28266, 0.65833], rel=1e-3)


def test_a_likelihood_that_is_rounding_is_no_better_answer(monkeypatch):
    """Seen through a window far from it, a narrow Gumbel's chance is 0 / 0
    in doubles, and its log-likelihood came out at 0: it is -297."""
    ages = {"x": [3, 3, 4, 20], "c": [1, -1, -1, -1], "tl": [0, 0, 0, 18]}
    ages["n"] = [11, 33, 13, 11]
    # (there is none, as the rows only touch at 3: no member is above the law
    # that the family tends to. By a rounded likelihood one was, by 0.0006)
    with pytest.raises(NoFiniteMaximumError, match="only touch"):
        sp.Gumbel.fit(**ages)
    with fit_anyway(), pytest.warns(UserWarning, match="No finite maximum"):
        model = sp.Gumbel.fit(**ages)
    assert model.maximum == "no finite maximum"
    assert model.maximum_exists is False

    # and were there one, the search from other starts would not take the 0
    def yes(self):
        self.answer = True
        return True

    monkeypatch.setattr(optimised_fit._BestExists, "__call__", yes)
    with (
        fit_anyway(),
        pytest.warns(UserWarning, match="no other start that was tried"),
    ):
        model = sp.Gumbel.fit(**ages)
    assert model.maximum == "unverified"
    # (it is level with the limit, and no higher)
    data = sp.SurpyvalData(**ages)
    limit = best_limit(sp.Gumbel, data).log_likelihood
    assert limit - 1e-6 < -model.neg_ll() < limit
    assert likelihood_at(sp.Gumbel, data, model.params) < limit


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("name", ["Logistic", "GumbelLEV", "Normal", "Gumbel"])
def test_the_search_from_other_starts_takes_every_kind_of_row(
    name, monkeypatch
):
    """The family's own start is of failures at known ages alone: a Logistic
    refused left censored rows, and a Normal data without a failure at a
    known age, in place of the fit."""

    def yes(self):
        self.answer = True
        return True

    monkeypatch.setattr(optimised_fit._BestExists, "__call__", yes)
    law = getattr(sp, name)
    for data in (
        dict(x=[3, 3, 4, 20], c=[1, -1, -1, -1], tl=[0, 0, 0, 18]),
        dict(x=[5, 6, 9, 2], c=[1, 1, 1, -1], tl=[4, 4, 8, 0]),
    ):
        with fit_anyway():
            assert law.fit(**data).maximum == "unverified"
    ranges = [[3, 5], [4, 9], [2, 2], [8, 8]]
    for c in ([2, 2, 1, -1], [2, 2, 0, 1], [2, 2, -1, -1]):
        starts = law._starts_by_data(sp.SurpyvalData(ranges, c))
        assert len(starts) == 9 and np.isfinite(starts).all()


def test_a_higher_fit_that_fails_its_checks_says_that_it_stopped_short(
    monkeypatch,
):
    monkeypatch.setattr(optimised_fit, "PASSED_CHECKS", ())
    with pytest.warns(UserWarning, match="this fit stopped short") as said:
        model = sp.BetaGeometric.fit(**SHORT)
    assert model.maximum == "unverified"
    named = str(said[0].message).partition("near init=")[2].rstrip(".")
    monkeypatch.undo()
    better = sp.BetaGeometric.fit(**SHORT, init=json.loads(named))
    assert better.maximum == "verified"
    assert better.neg_ll() < model.neg_ll() - 1e-4
    assert model.to_dict()["stopped_short"] == "short"
    assert "stopped short of it" in model.maximum_check().why


def _own(name):
    law = type(getattr(sp, name))
    return type("Mine", (law,), {"__module__": "mine"})(name)


@pytest.mark.parametrize("tl", [None, [0, 1, 1]])
@pytest.mark.parametrize("name", ["Normal", "Gumbel", "Logistic"])
def test_a_law_of_the_users_own_that_stops_at_the_spike_is_told(name, tl):
    """The ranges only touch at 5, and the search ran up to that limit."""
    ranges = {"x": [[1, 5], [5, 8], [2, 5]], "c": [2, 2, 2], "tl": tl}
    with pytest.warns(UserWarning, match="intervals that abut there"):
        model = _own(name).fit(**ranges)
    assert model.maximum == "no finite maximum"


def test_a_law_of_the_users_own_that_cannot_gather_is_not_told_that_it_does():
    ranges = {"x": [[1, 5], [5, 8], [2, 5]], "c": [2, 2, 2]}
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        Halved("Weibull").fit(**ranges)
    assert not any("abut" in str(one.message) for one in said)


UP_TO_5 = {"x": [1, 2, 3, 4, 5], "c": [1] * 5, "tr": [2, 6, 4, 8, 9]}
#: Samples on which SurPyval's laws are refused, or warn, each for another
#: reason, on ages from 1 (a Beta's are a tenth of them)
NONE_OR_DOUBT = {
    "times that meet": {"x": [[1, 5], [5, 8], [2, 5]], "tl": [0, 1, 1]},
    "ranges that share an age": {"x": [[1, 5], [3, 4], [2, 3.5]]},
    "ranges that only touch": {"x": [[1, 3], [3, 5]]},
    "found failed early": {"x": [2, 1, 4], "c": [-1, 1, 1]},
    "found failed late": {"x": [2, 1, 4], "c": [1, -1, -1]},
    "at their own limits": {"x": [2, 3, 4], "tr": [2, 3, 4]},
    "one at its own limit": {"x": [1, 2, 3], "tr": [1, 5, 5]},
    "nothing failed": UP_TO_5,
    "windows on ages": {
        "x": [1, 6, 4, 3, 2, 7],
        "c": [0, 0, 0, 0, 0, 1],
        "tr": [3, 8, 4, 5, 3, 9],
    },
    "windows on two ages": {"x": [3, 4, 4], "tr": [5, 6, 6]},
    "looked at once": {"x": [1, 2, 3, 4, 5, 6], "c": [1, -1, 1, 1, -1, -1]},
}
LAWS = [
    *("Weibull", "LogNormal", "LogLogistic", "Normal", "Logistic", "Gumbel"),
    *("GumbelLEV", "Exponential", "Rayleigh", "Gamma", "Beta", "Uniform"),
    *("Gompertz", "DiscreteWeibull", "Poisson", "Geometric"),
]


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("share", [False, True], ids=["", "lfp"])
@pytest.mark.parametrize("which", NONE_OR_DOUBT)
@pytest.mark.parametrize("name", LAWS)
def test_a_users_own_law_is_never_silent_where_ours_is_not(name, which, share):
    """("MLE Failed" counts: it says that the numbers are where the search
    began, and so no estimate.)"""

    def outcome(law):
        data = {k: np.array(v, float) for k, v in NONE_OR_DOUBT[which].items()}
        for key in {"x", "tl", "tr"} & set(data):
            data[key] = data[key] / (10 if name == "Beta" else 1)
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            try:
                model = law.fit(**data, lfp=share)
            except ValueError as refusal:
                return None, type(refusal), str(refusal)
        texts = [str(w.message) for w in said]
        failed = "MLE Failed; returning the optimiser's starting point"
        told = [t for t in texts if "maximum" in t or t.startswith(failed)]
        return model, None, " ".join(told)

    _, refused, said = outcome(getattr(sp, name))
    model, theirs, told = outcome(_own(name))
    if refused is NoFiniteMaximumError or (refused is None and said):
        assert told, (refused, said)
    if model is not None:
        assert model.maximum != "verified" and model.maximum_exists is None
    if refused is None:
        assert theirs is None


@pytest.mark.parametrize("name", ["Weibull", "LogNormal", "Gamma"])
def test_too_few_failures_for_ours_are_too_few_for_a_users_own(name):
    """The count of distinct failures holds of any law, where ours has no
    maximum on the data."""
    for x, c in (([4, 4, 3], [0, 1, 1]), ([4, 4, 4], [0, 0, 0])):
        with pytest.raises(NoFiniteMaximumError, match="1 distinct"):
            _own(name).fit(x, c=c)


def test_a_law_with_only_our_name_is_told_too():
    """A CustomDistribution has no class of ours behind it."""
    law = sp.CustomDistribution(
        "Weibull",
        lambda x, *p: (x / p[0]) ** p[1],
        ["alpha", "beta"],
        ((0, None), (0, None)),
        (0, np.inf),
    )
    with pytest.warns(UserWarning, match="With SurPyval's Weibull") as said:
        model = law.fit([[1, 5], [3, 4], [2, 3.5]], c=[2, 2, 2], lfp=True)
    assert "a single failure time" in " ".join(str(w.message) for w in said)
    assert model.maximum_exists is None
    named = sp.CustomDistribution(
        "Nobodys", lambda x, *p: x / p[0], ["a"], ((0, None),), (0, np.inf)
    )
    assert ours_behind(named) is None


AGES = {"x": [2, 4, 8, 2, 4, 8], "Z": np.array([[0], [1], [2]] * 2, float)}


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("family", ["PH", "AFT", "PO"])
@pytest.mark.parametrize("theirs", ["law", "regression", "both"])
def test_a_regression_of_the_users_own_is_told_and_not_refused(family, theirs):
    """The ages are explained exactly: ours tighten without end."""
    law = "LogLogistic" if family == "PO" else "Weibull"
    make = getattr(sp, family)
    with pytest.raises(NoFiniteMaximumError, match="tightens without end"):
        make(getattr(sp, law)).fit(**AGES)
    fitter = make(getattr(sp, law) if theirs == "regression" else _own(law))
    if theirs != "law":
        fitter = _users(fitter)
    with pytest.warns(UserWarning, match=f"With SurPyval's {law}") as said:
        try:
            model = fitter.fit(**AGES)
        except NoFiniteMaximumError:
            raise
        except ValueError:  # (what the search reached cannot be reported)
            model = None
    text = next(str(w.message) for w in said if "With Sur" in str(w.message))
    assert "tightens without end" in text and "a model of your own" in text
    assert model is None or model.maximum_exists is None


class Waves(ProportionalHazardsFitter):
    """A hazard of the user's, with many peaks in the coefficient."""

    __module__ = "mine"

    def _times(self, Z, *p):
        return 1 + 3 * anp.sin(6 * anp.dot(Z, anp.array(p[2:]))) ** 2

    def Hf(self, x, Z, *p):
        return sp.Weibull.Hf(x, *p[:2]) * self._times(Z, *p)

    def hf(self, x, Z, *p):
        return sp.Weibull.hf(x, *p[:2]) * self._times(Z, *p)

    def log_sf(self, x, Z, *p):
        return -self.Hf(x, Z, *p)

    def log_df(self, x, Z, *p):
        return anp.log(self.hf(x, Z, *p)) - self.Hf(x, Z, *p)


def test_a_hazard_of_the_users_own_on_our_weibull_is_not_proven():
    waves = copy.copy(sp.WeibullPH)
    waves.__class__ = Waves
    rng = np.random.default_rng([20461226, 99, 0])
    Z = rng.normal(size=(25, 1))
    x = 5 * rng.weibull(1.5, 25) + 0.01
    c = (rng.random(25) < 0.2).astype(int)
    model = waves.fit(x, Z=Z, c=c)

    def ll(*p):
        return float(
            np.sum((c == 0) * np.log(waves.hf(x, Z, *p)) - waves.Hf(x, Z, *p))
        )

    # (0 is a peak in their coefficient, and far from the best)
    assert ll(10.97, 1.166, -0.9903) > ll(*model.params) + 1.8
    assert model.maximum != "verified" and model.maximum_exists is None
    assert model.maximum_check().status == "not known"


def test_a_law_of_the_users_own_that_stops_at_a_limit_of_ours_is_told():
    """Ages in step with the chance of failure: a Beta tends to a constant
    chance. One of another shape does not come near it, and is not told."""
    data = {"x": [0.2, 0.1, 0.4], "c": [-1, 1, 1]}
    with pytest.warns(UserWarning, match="stopped level with it") as said:
        model = _own("Beta").fit(**data)
    assert "SurPyval's Beta tends to the same chance" in str(said[0].message)
    assert model.maximum == "no finite maximum"
    assert model.maximum_exists is None
    # (a refit whose caller reads the label says nothing)
    with warnings.catch_warnings(), quiet_maximum_warnings():
        warnings.simplefilter("error")
        assert _own("Beta").fit(**data).maximum == "no finite maximum"

    fitted = _own("Beta")
    surv = sp.SurpyvalData(**data)
    limit = limit_to_beat(sp.Beta, surv).log_likelihood
    options = (False, False, False, None, 1.0)
    for ll, level in ((limit, True), (limit - 0.01, False), (0.0, False)):
        results = {"_neg_ll": -ll, "params": [1.0, 1.0]}
        for alone in (False, True):
            with warnings.catch_warnings(record=True) as said:
                warnings.simplefilter("always")
                told = fitted._warn_as_of_ours(surv, results, *options, alone)
            assert told is level
            # (a search that did not pass its checks has its own warning)
            assert level or not alone or not said


def test_a_search_that_stalled_at_a_limit_is_told_to_try_another_init():
    """That the data have no better answer is known of ours alone, whose
    search is held to the limit: the user's stops at it, and there is one."""
    ages = {
        "x": [4.8, 1.7, 1.7, 6.1, 7.8, 4.9, 1.8],
        "tl": [4.6544, 1.5689, 1.56635, 6.0178, 7.75616, 4.80264, 1.66675],
    }
    ours = sp.Logistic.fit(**ages)
    with pytest.warns(UserWarning) as said:
        model = _own("Logistic").fit(**ages)
    text = " ".join(str(w.message) for w in said)
    assert "try another `init`" in text and "the data do not tell" not in text
    assert model.maximum_exists is None
    again = _own("Logistic").fit(**ages, init=ours.params)
    assert again.neg_ll() < model.neg_ll() - 0.5
    assert again.neg_ll() == pytest.approx(ours.neg_ll(), abs=1e-6)


def test_a_law_of_the_users_own_is_held_to_the_limit_of_a_truncated_fit():
    ages = {"x": [1, 6, 4, 3, 2, 7], "c": [0, 0, 0, 0, 0, 1]}
    with pytest.warns(UserWarning, match="stopped level with it"):
        model = _own("DiscreteWeibull").fit(**ages, tr=[3, 8, 4, 5, 3, 9])
    assert model.maximum == "no finite maximum"


@pytest.mark.filterwarnings("ignore:All-NaN slice")
def test_a_law_of_the_users_own_is_told_why_ours_rises_without_end():
    """That limit has no value to be held to, and the proof is not about
    theirs."""
    law = _own("Uniform")
    law.name = "Mine"
    with pytest.warns(UserWarning) as said:
        model = law.fit([1, 2, 3], tr=[1, 5, 5])
    (text,) = [str(w.message) for w in said if "SurPyval's" in str(w.message)]
    assert text.startswith(
        "With SurPyval's Uniform the likelihood has no maximum on this data: "
        "a failure at the end of its own window"
    )
    assert "Whether Mine, a distribution of your own, has a max" in text
    assert model.maximum == "not proven" and model.maximum_exists is None


def test_a_users_own_law_that_warns_itself_says_so_once():
    law = _users(sp.Weibull)
    with pytest.warns(UserWarning, match="did not reach a verified") as said:
        model = law.fit([2, 3, 4], tr=[2, 3, 4])
    assert len(said) == 1 and model.maximum == "unverified"
    # and one with nothing against it, or with no law of ours behind it, none
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for windows in ({}, {"tl": [1, 2, 3, 4, 5]}):
            assert law.fit(X, **windows).maximum == "not proven"
    assert ours_behind(law) is sp.Weibull
    assert ours_behind(sp.Discretize(law)).dist is sp.Weibull
    assert ours_behind(object()) is None


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("name", ["HPP", "CrowAMSAA", "Duane"])
@pytest.mark.parametrize("change", [False, True])
def test_a_process_of_the_users_own_is_not_known_by_its_name(name, change):
    x = [2, 5, 9, 13, 14, 15, 15.5, 16, 16.4, 17, 18, 20]
    ours = getattr(sp.recurrent, name)
    known = []
    for process in (ours, _users(ours)):
        fitter = sp.recurrent.ChangePoint(process) if change else process
        model = fitter.fit(x)
        known.append((mc.options_of(model), model.maximum_exists))
    assert known[0][0] == set()
    assert known[0][1] is not None or change
    assert known[1] == ({"distribution"}, None)


ALIASED = {
    "CoxPH": lambda Z: sp.CoxPH.fit(T, Z=Z, c=T_C),
    "CoxPH strata": lambda Z: sp.CoxPH.fit(T, Z=Z, c=T_C, strata=[0, 1] * 5),
    "WeibullPH": lambda Z: sp.WeibullPH.fit(T, Z=Z, c=T_C),
    "WeibullAFT": lambda Z: sp.WeibullAFT.fit(T, Z=Z, c=T_C),
    "PO": lambda Z: sp.PO(sp.LogLogistic).fit(T, Z=Z, c=T_C),
    "ExponentialAH": lambda Z: sp.ExponentialAH.fit(T, Z=Z, c=T_C),
    "Distributional": lambda Z: sp.WeibullDistributional.fit(T, Z=Z, c=T_C),
    "FineGray": lambda Z: sp.FineGray.fit(T, Z=Z, e=T_E, event="a"),
    "causes": lambda Z: sp.CompetingRisksProportionalHazards.fit(
        T, Z=Z, e=T_E
    ),
    "DiscreteTime": lambda Z: sp.DiscreteTimeRegression.fit(
        [1, 2, 3, 1, 2, 3, 1, 2, 3, 2], Z=Z, c=T_C
    ),
}
ALIASED_EVENTS = {
    "AndersenGill": lambda Z: sp.AndersenGill.fit(R_X, Z=Z, i=R_I, c=R_C),
    "PWP": lambda Z: sp.PrenticeWilliamsPeterson.fit(R_X, Z=Z, i=R_I, c=R_C),
    "HPP": lambda Z: sp.ProportionalIntensityHPP.fit(R_X, Z=Z, i=R_I, c=R_C),
}


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("beside", BESIDE)
@pytest.mark.parametrize("name", [*ALIASED, *ALIASED_EVENTS])
def test_a_coefficient_that_cannot_be_told_changes_no_answer(name, beside):
    """It is written as nan once the fit is judged, which is the same fit."""
    if name in ALIASED:
        model = ALIASED[name](np.c_[ONE, BESIDE[beside]])
    else:
        model = ALIASED_EVENTS[name](np.c_[R_ONE, R_BESIDE[beside]])
    assert not mc.changed(model)
    if model.maximum == "verified":
        assert model.maximum_check().status == "proven"
    saved = sp.from_dict(json.loads(json.dumps(model.to_dict())))
    copied = pickle.loads(pickle.dumps(model))
    for each in (saved, copied, copy.deepcopy(model)):
        assert each.maximum == model.maximum
        assert each.maximum_gap == model.maximum_gap
        assert each.maximum_exists is model.maximum_exists


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_coefficient_that_the_user_changes_is_seen():
    # (0 in place of nan is where the fit was judged: the proof is of that)
    for at, value in ((0, 0.3), (0, 0.0), (1, 0.5)):
        for in_place in (False, True):
            model = sp.CoxPH.fit(T, Z=np.c_[ONE, np.ones(10)], c=T_C)
            assert np.isnan(model.beta[1]) and not mc.changed(model)
            beta = model.beta if in_place else model.beta.copy()
            beta[at] = value
            if not in_place:
                model.beta = beta
            assert mc.changed(model), (at, value, in_place)


@pytest.mark.parametrize("how", ["MPS", "MSE", "MPP", "MOM"])
@pytest.mark.parametrize(
    "state, gap", [("not applicable", None), ("verified", 1e-9)]
)
def test_another_measure_is_never_called_the_likelihood(how, state, gap):
    """Whatever ``maximum`` says of the fit: one by spacings can be proven the
    highest, by a theorem that is not about the likelihood."""
    model = sp.Weibull.fit(X, how=how)
    model.maximum, model.maximum_gap = state, gap
    by_likelihood = sp.Weibull.fit(X).maximum_check()
    assert "Theorem" in by_likelihood.theorem
    assert mc.measure_of(model) == how
    answer = model.maximum_check()
    assert answer.measure == how
    assert MEASURES[how] in str(answer)
    # Its theorems are those of the other measures
    assert model.maximum_exists is True
    # (``None``: that of the answer itself)
    for named in (answer.theorem, answer.exists_theorem or answer.theorem):
        assert not named or named.startswith("proofs/other_measures: ")
    assert answer.exists_theorem or answer.theorem


def test_the_best_of_some_is_said_to_be_that():
    """A fit that is proven the best of some values only, with others held."""
    some = "every baseline with these coefficients"
    of_some = dataclasses.replace(
        MaximumCheck.proven(1e-9, exists=None), region=some
    )
    said = repr(of_some)
    assert f"the fit is the best of {some}, within 1e-09" in said
    assert "A best one exists: not known" in said
    assert "The highest" not in said
    of_all = MaximumCheck.proven(1e-9)
    both = mc._checked_parts({"a": of_some, "b": of_all})
    assert (both.status, both.region) == ("proven", some)
    assert both.maximum_exists is None
