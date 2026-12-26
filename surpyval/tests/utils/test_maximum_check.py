"""``maximum_exists`` and ``maximum_check()``: what the table of proofs
(``utils.maximum_check.PROOFS``) makes of a proof that is plugged in."""

import inspect
import json

import pytest

import surpyval as sp
from surpyval.tests.conformance.registry import CASES
from surpyval.univariate.competing_risks import ParametricCompetingRisks
from surpyval.utils import maximum_check as mc
from surpyval.utils.maximum_check import (
    MEASURES,
    PROOFS,
    MaximumCheck,
    ProofEntry,
)

HERE = __name__
X = [4, 7, 9, 12, 15]
# The answers that the functions below give, set by each test
ANSWERS: dict = {}


def exists(model):
    return ANSWERS["exists"]


def check(model):
    return ANSWERS["check"]


@pytest.fixture
def plugged(monkeypatch):
    """Plug in answers for a Parametric fit by maximum likelihood."""

    def plug(said=None, slow=None, measures=("likelihood",)):
        ANSWERS.update(exists=said, check=slow)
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
    model.maximum = "no finite maximum"
    assert mc.asked(model).exists is True
    assert model.maximum_exists is None
    assert "one of them is wrong" in model.maximum_check().why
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
        lambda: sp.KaplanMeier.fit(X),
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
        plugged(said, slow)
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


def test_a_saved_answer_of_another_kind_is_refused():
    saved = {**not_proven().to_dict(), "maximum_exists": "yes"}
    with pytest.raises(ValueError, match="'maximum_exists' must be"):
        sp.from_dict(saved)
