"""What the proofs of every model rest on, one step at a time.

Each test here fails when one step of ``maximum_proof.ceiling`` or of the
gate in ``maximum_check`` is left out or loosened, and most such faults give a
proof of what is not so. The numbers are written out, and not taken from the
modules: a test that reads its error from the constant that it is about cannot
notice when that changes.
"""

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.competing_risks import ParametricCompetingRisks
from surpyval.utils import maximum_check as mc
from surpyval.utils.maximum_check import (
    MaximumCheck,
    ProofEntry,
    options_of,
)
from surpyval.utils.maximum_proof import (
    Proof,
    _corners,
    ceiling,
    concave_state,
)

X = [4, 7, 9, 12, 15, 21]


def everywhere(t):
    return True


@pytest.mark.parametrize("off", [0.0, 0.2, 0.24])
@pytest.mark.parametrize("d", [1, 2, 3, 4, 6])
def test_a_function_that_rises_for_ever_has_no_ceiling(d, off):
    """A parabola on one side of a plane, and rising by next to nothing on
    the other: concave, with no top. Its slopes are as close to those of a
    parabola with one as they can be. With the error that is allowed for in
    each (a quarter of the points' distance, 1e-5, over ``d``), put where it
    hides the most, they are closer still.

    The fault: ``SLOPES_AGREE`` nearer to 1, not divided by the number of
    parameters, or asked of the mean of the points and not of the worst."""
    w = -_corners(d)[0]

    def slope(t):
        u = float(w @ t)
        if u <= 0:
            return -t
        return -(t - u * w) + (1e-12 - off / d * 1e-5) * w

    assert ceiling(slope, np.zeros(d), np.eye(d), everywhere) is None


@pytest.mark.parametrize("d", [1, 2, 3, 6])
def test_the_ceiling_at_the_top_of_a_parabola(d):
    """At its top the points are 1e-4 away and the slopes as long. An error
    of a quarter of that over ``d`` in each of the two that are compared makes
    ``1e-4 (1e-4 + 2 / 4d 1e-4)``.

    The fault: ``SLOPES_OFF`` of 0, or allowed for once, or taken off."""
    short = ceiling(lambda t: -t, np.zeros(d), np.eye(d), everywhere)
    assert short == pytest.approx(1e-8 * (1 + 0.5 / d), rel=1e-9, abs=0)


def test_an_edge_among_the_points_that_a_maximum_is_known_from():
    """With two parameters and points 1e-5 away the highest point is known to
    be in a triangle of 6.7e-5: ``2 most / falls``, with the ``most`` of the
    test above and ``falls`` of ``(1/2 - 1/8) 1e-5``. An edge at 5.5e-5 cuts
    that, and could take the highest point away. (Points at 1e-4 are past it.)

    The fault: the triangle is not looked at, or is a half as large, or the
    error of the slopes is left out of ``falls``."""
    out = _corners(2)[0]

    def found(edge):
        return ceiling(
            lambda t: -t, np.zeros(2), np.eye(2), lambda t: out @ t < edge
        )

    assert found(5.5e-5) is None
    assert found(6.8e-5) == pytest.approx(1.25e-10, rel=1e-9, abs=0)


def test_a_gap_above_the_limit_is_no_proof():
    """The fault: a ceiling is found, and not compared with 1e-6, in
    ``Proof.holds`` or in ``concave_state``."""
    assert Proof(np.zeros(1), 1e-6, False).holds
    assert not Proof(np.zeros(1), 1.01e-6, False).holds
    assert not Proof(np.zeros(1), None, False).holds
    # 0.00099 standard errors from the top there is a ceiling, 1.2e-6 above
    at = np.array([0.00099])
    short = ceiling(lambda t: -t, at, np.eye(1), everywhere)
    assert 1e-6 < short < 1.3e-6
    assert concave_state(lambda t: -t, at, np.eye(1)) == ("not proven", None)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_penalty_on_some_covariates_is_a_penalty():
    """The fault: a 0 among the penalties is read as none, and the proofs of
    the fit without a penalty are asked."""
    Z = np.random.default_rng(1).normal(size=(6, 2))
    for penalizer in ([0.0, 5.0], [5.0, 0.0]):
        for fitter in (sp.CoxPH, sp.WeibullPH):
            model = fitter.fit(X, Z, penalizer=penalizer)
            assert options_of(model) == {"penalty"}


@pytest.mark.parametrize("by", [1e-6, -1e-9])
def test_parameters_changed_by_a_hair_are_changed(by):
    """On a million units a millionth can cost more than the gap says.

    The fault: parameters that are close count as the same, and keep the
    proof."""
    model = sp.Weibull.fit(X)
    assert model.maximum_check().status == "proven"
    model.params = np.array(model.params) * (1 + by)
    assert model.maximum_check().status != "proven"


def test_parts_by_two_measures_are_not_the_best_of_one():
    """Two proofs, of a likelihood and of spacings.

    The fault: their gaps are added, and the whole is called proven."""
    x, e = [1, 2, 3, 4, 6, 8], ["a", "b", "a", "b", "a", "b"]
    mixed = ParametricCompetingRisks.fit(x, e, dist=sp.Weibull)
    other = ParametricCompetingRisks.fit(x, e, dist=sp.Weibull, how="MPS")
    other.models["b"]._proof = MaximumCheck.proven(1e-9)
    assert mixed.maximum_check().status == "proven"
    mixed.models["b"] = other.models["b"]
    assert mixed.maximum_check().status == "not known"


def _shown(model, proof):
    """``model`` as a fit that only a proof made with it has settled."""
    model.maximum, model.maximum_gap = "not proven", None
    model._proof = proof
    return model


def test_what_the_parts_are_short_by():
    """The fault: a whole is said to be as close as its best or its worst
    part, where the gaps add up, or as the nearest of its peaks."""
    x, e = [1, 2, 3, 4, 6, 8], ["a", "b", "a", "b", "a", "b"]
    model = ParametricCompetingRisks.fit(x, e, dist=sp.Weibull)
    for name, gap in (("a", 4e-7), ("b", 5e-7)):
        _shown(model.models[name], MaximumCheck.proven(gap))
    answer = model.maximum_check()
    assert answer.status == "proven" and answer.gap == pytest.approx(9e-7)
    for name, distance in (("a", 3e-4), ("b", 1e-4)):
        _shown(model.models[name], MaximumCheck.peak(distance))
    answer = model.maximum_check()
    assert (answer.status, answer.distance) == ("peak", 3e-4)


def test_a_proof_has_to_allow_every_option(monkeypatch):
    """The fault: a proof that allows one of a fit's options is asked, though
    it is not about the other."""
    entry = ProofEntry("ParametricRegressionModel", "a:b", allows=("fixed",))
    monkeypatch.setattr(mc, "PROOFS", (entry,))
    model = sp.WeibullPH.fit(X, [[0], [1], [0], [1], [1], [0]])
    for options, asked in (
        (set(), [entry]),
        ({"fixed"}, [entry]),
        ({"fixed", "distribution"}, []),
    ):
        monkeypatch.setattr(mc, "options_of", lambda model: options)
        assert list(mc._entries(model, "likelihood")) == asked


def test_a_proof_is_not_saved_with_other_parameters():
    """The fault: it is, and the restored model says that they are proven."""
    model = _shown(sp.Weibull.fit(X), MaximumCheck.proven(1e-9))
    again = sp.from_dict(model.to_dict())
    assert again.maximum_check().status == "proven"
    model.params = np.array([1.0, 9.0])
    again = sp.from_dict(model.to_dict())
    assert again.maximum_check().status != "proven"


def test_no_highest_point_by_a_search_is_not_enough():
    """The fault: "there is none" is said of a regression whose search ended
    so in doubles, and not from the data."""
    plain = sp.Weibull.fit(X)
    regression = sp.WeibullPH.fit(X, [[0], [1], [0], [1], [1], [0]])
    for model, said in ((plain, True), (regression, False)):
        model.maximum, model.maximum_gap = "local maximum", None
        model._no_highest_point = True
        assert mc._no_highest_point(model) is said
