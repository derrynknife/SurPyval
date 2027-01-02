"""What is proven of a one-sample fit that is not by maximum likelihood, by
``maximum_exists`` and ``maximum_check()`` (``_other_measures``)."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.utils.no_maximum import NoFiniteMaximumError

#: Skewed to the right, and to the left
RIGHT, LEFT = [10, 11, 13, 17, 27.5, 48], [10, 14, 16, 17, 17.5, 18]


def _fit(name, x, **options):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = getattr(sp, name).fit(x, **options)
    return model, caught


@pytest.mark.parametrize("how", ["MPS", "MSE", "MPP", "MOM"])
@pytest.mark.parametrize("name", ["Weibull", "LogNormal", "Exponential"])
def test_a_plain_fit_is_proven(name, how):
    model, caught = _fit(name, RIGHT, how=how)
    found = model.maximum_check()
    assert not caught
    assert (found.status, found.measure) == ("proven", how)
    assert found.gap <= 1e-6
    assert model.maximum_exists is True
    # A fit by spacings says so itself, searched for or not (an Exponential
    # is); else the likelihood's own word is about the likelihood
    says = how == "MPS"
    assert model.maximum == ("verified" if says else "not applicable")
    assert model.maximum_gap == (found.gap if says else None)


@pytest.mark.parametrize("how", ["MPS", "MPP", "MOM"])
def test_an_offset(how):
    good, _ = _fit("Weibull", RIGHT, how=how, offset=True)
    assert good.maximum_exists is True
    found = good.maximum_check()
    assert found.status == "proven"
    assert found.gap <= 1.1e-6
    # (the Gumbel that a Weibull tends to has a skewness of -1.14)
    x = LEFT if how != "MOM" else [1, 8, 9, 9.5, 9.8, 10, 10.1]
    off, caught = _fit("Weibull", x, how=how, offset=True)
    found = off.maximum_check()
    assert (found.status, found.maximum_exists) == ("none", False)
    assert found.why
    assert caught


def test_a_better_member_is_shown():
    model, _ = _fit("Weibull", RIGHT, how="MSE")
    model._proof = None
    # (set past the model, which would say that they were changed)
    vars(model)["_proven_params"] = None
    vars(model)["params"] = model.params * 1.2
    found = model.maximum_check()
    assert found.status == "beaten"
    assert found.by > 1e-4
    vars(model)["params"] = found.params
    assert model.maximum_check().status == "proven"


def test_what_is_not_known():
    model, _ = _fit("LogNormal", RIGHT, how="MSE", offset=True)
    assert model.maximum_check().status == "not known"
    model, _ = _fit("Gamma", RIGHT, how="MPS")
    assert model.maximum_check().status == "exists"
    model, _ = _fit("Weibull", RIGHT, how="MOM", fixed={"beta": 1.5})
    assert model.maximum_exists is None


def test_spacings_in_a_window():
    for name, status in (
        ("Exponential", "proven"),
        ("Rayleigh", "proven"),
        ("Weibull", "not known"),
    ):
        model, _ = _fit(name, RIGHT, how="MPS", tl=9.0, tr=60.0)
        assert model.maximum_check().status == status


@pytest.mark.parametrize("how", ["MPS", "MSE", "MPP", "MOM"])
def test_the_answer_is_saved_with_the_model(how):
    model, _ = _fit("Weibull", RIGHT, how=how)
    back = sp.from_dict(model.to_dict())
    assert back.maximum_exists is True


def test_a_gap_with_no_limit_is_no_proof(monkeypatch):
    from surpyval.univariate.parametric import _other_measures as ours

    model, _ = _fit("Weibull", RIGHT, how="MPS", offset=True)
    wide = ours.offset_spacings.Verdict(True, "", 0.13)
    monkeypatch.setattr(ours.offset_spacings, "best_offset", lambda *a: wide)
    assert ours.check_spacings(model).status == "exists"
    model, _ = _fit("Weibull", RIGHT, how="MSE")
    wide = ours.squares_proof.Ceiling(0.13)
    monkeypatch.setattr(
        ours.squares_proof, "least_squares_ceiling", lambda *a: wide
    )
    assert ours.check_squares(model).status == "exists"


def test_a_fit_no_member_beats_by_much_can_have_no_best():
    x, c = [[2, 2], [1, 2], [2, 2], [5, 5], [2, 2]], [0, 2, 0, 1, 0]
    model, caught = _fit("Gumbel", x, c=c, n=[1, 3, 2, 2, 3], how="MSE")
    found = model.maximum_check()
    assert "No best least-squares" in str(caught[0].message)
    assert (found.status, found.maximum_exists) == ("not known", None)
    assert "no member's sum of squares is lower by more than" in found.why


@pytest.mark.parametrize("x, said", [([1, 3], False), ([2, 4, 4], True)])
def test_moments_of_an_offset_exponential_on_two_ages(x, said):
    # At 1 and 3 the member that starts at 1 has both moments
    model, caught = _fit("Exponential", x, how="MOM", offset=True)
    assert bool(caught) is said
    assert model.maximum_exists is (False if said else None)


@pytest.mark.parametrize("rr", ["x", "y"])
@pytest.mark.parametrize("offset", [False, True])
@pytest.mark.parametrize(
    "name",
    ["Normal", "Weibull", "Gumbel", "Uniform", "Exponential", "Rayleigh"],
)
def test_a_level_plot_is_refused_with_the_running_units_on_it(
    name, offset, rr
):
    # The units still running plotted at the chance of the one failure: a
    # Normal came back "proven", with a sigma of -5e15
    dist = getattr(sp, name)
    if offset and name in ("Normal", "Gumbel", "Uniform"):
        pytest.skip("no offset")
    given = dict(x=[0.2, 0.5, 0.7], c=[0, 1, 1], how="MPP", rr=rr)
    if name in ("Exponential", "Rayleigh") and not offset:
        model = dist.fit(**given, on_d_is_0=True)
        assert model.maximum_check().status == "proven"
        return
    said = []
    for on in (False, True):
        with pytest.raises(NoFiniteMaximumError) as refused:
            dist.fit(**given, on_d_is_0=on, offset=offset)
        said.append(str(refused.value))
    assert said[0] == said[1]


def test_a_plot_with_two_ages_of_failure_keeps_its_numbers():
    model = sp.Weibull.fit(
        [1, 2, 3, 4], c=[0, 1, 0, 1], how="MPP", on_d_is_0=True
    )
    assert model.params == pytest.approx([5.56517038, 0.9077824], rel=1e-7)


_PAGE = "proofs/other_measures: "


@pytest.mark.parametrize(
    "name, options, fit_by, exists_by",
    [
        ("Weibull", dict(how="MPS"), "Theorem 6", "Theorem 7"),
        ("Weibull", dict(how="MPS", fixed={"beta": 2.0}), "Theorem 6", ""),
        ("Gamma", dict(how="MPS", tl=5.0), "", None),
        ("Weibull", dict(how="MPS", tl=9.0, offset=True), "", None),
        ("Exponential", dict(how="MPS"), "Theorem 8", "Theorem 8"),
        ("Exponential", dict(how="MPS", tl=5.0), "Theorem 25", "Theorem 25"),
        ("BirnbaumSaunders", dict(how="MPS"), "", ""),
        ("Uniform", dict(how="MPS"), "Theorem 9", "Theorem 9"),
        ("Uniform", dict(how="MPS", tl=9.0), "", None),
        ("Uniform", dict(how="MPS", tr=50.0), "", None),
        ("Weibull", dict(how="MSE"), "Theorem 18", "Theorem 16"),
        ("Weibull", dict(how="MSE", fixed={"beta": 2.0}), "", None),
        (
            "Weibull",
            dict(how="MSE", offset=True),
            "Theorem 42",
            "Theorem 42",
        ),
        ("LogNormal", dict(how="MSE", offset=True), "", None),
        ("Weibull", dict(how="MOM"), "", "Theorem 4"),
        ("Weibull", dict(how="MOM", fixed={"beta": 2.0}), "", None),
    ],
)
def test_a_theorem_is_named_only_of_what_it_speaks_of(
    name, options, fit_by, exists_by
):
    # A window, an offset or a held value is another model's measure
    model, _ = _fit(name, RIGHT, **options)
    found = model.maximum_check()
    assert found.theorem == (_PAGE + fit_by if fit_by else "")
    if exists_by is None:
        assert (found.status, found.maximum_exists) == ("not known", None)
    else:
        want = _PAGE + exists_by if exists_by else ""
        assert found.exists_theorem == want


@pytest.mark.parametrize("how", ["MPS", "MSE", "MPP", "MOM"])
def test_weights_that_are_no_counts_are_refused(how):
    with pytest.raises(ValueError, match="weights"):
        sp.Weibull.fit(RIGHT, w=[1, 2, 0.5, 1, 3, 1], how=how)


def test_a_uniform_in_a_window_is_not_proven():
    # Its support has no ends of its own, and the window went unseen: this was
    # "proven", and is beaten by 0.018
    x, window = [3.4, 7.0], dict(tl=0.5, tr=8.0)
    model, _ = _fit("Uniform", x, how="MPS", **window)
    assert model.maximum_check().status == "not known"
    # (a window that both ends pass makes every such law as good)
    values = [
        sp.Uniform.neg_mean_D(
            np.array(x), np.zeros(2), np.ones(2), 0.5, 8.0, *ends
        )
        for ends in ((0.0, 9.0), (-3.68, 8.0), (-20.0, 30.0))
    ]
    assert np.ptp(values) < 1e-12


def test_two_theorems_ask_for_two_ages_or_for_none():
    # Theorem 10 is of failures at two ages; Theorem 4 takes one for these
    model, _ = _fit(
        "Exponential", [1, 4, 6], c=[0, 1, -1], how="MPS", offset=True
    )
    found = model.maximum_check()
    assert (found.theorem, found.exists_theorem) in (("", ""), ("", None))
    model, _ = _fit("Exponential", [5], how="MOM")
    assert model.maximum_check().exists_theorem == _PAGE + "Theorem 4"


@pytest.mark.parametrize("how", ["MPS", "MSE", "MOM"])
@pytest.mark.parametrize("name", ["Weibull", "Normal", "Exponential"])
def test_a_law_of_the_users_own_has_no_proof_by_its_name(name, how):
    # A class of the user's own that is named as one of the package's: its
    # chances can be anything, and no theorem is about them
    kind = type(getattr(sp, name))
    mine = type(kind.__name__, (kind,), {})(name)
    assert type(mine).__name__ == kind.__name__
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = mine.fit(RIGHT, how=how)
    found = model.maximum_check()
    assert (found.status, found.maximum_exists) == ("not known", None)
    assert found.theorem == ""
